/**
 * @file safety_shield.c
 * @brief HydBot-4W Deterministic 500 Hz STM32 Safety Shield & 4WS IK Implementation
 *
 * Strict C99, zero dynamic memory allocation, bounded O(1) execution per 2 ms tick.
 */

#include "safety_shield.h"

#include <math.h>
#include <string.h>

#ifndef HYDBOT_PI_F
#define HYDBOT_PI_F      3.14159265358979323846f
#endif
#ifndef HYDBOT_HALF_PI_F
#define HYDBOT_HALF_PI_F 1.57079632679489661923f
#endif

/* -------------------------------------------------------------------------- */
/* Internal Helpers                                                           */
/* -------------------------------------------------------------------------- */

static float clampf(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static uint16_t median3_u16(uint16_t a, uint16_t b, uint16_t c) {
    if (a > b) { uint16_t t = a; a = b; b = t; }
    if (b > c) { uint16_t t = b; b = c; c = t; }
    if (a > b) { uint16_t t = a; a = b; b = t; }
    return b;
}

static void write_u16_le(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static void write_i16_le(uint8_t *dst, int16_t v) {
    write_u16_le(dst, (uint16_t)v);
}

static uint16_t read_u16_le(const uint8_t *src) {
    return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8u));
}

static int16_t read_i16_le(const uint8_t *src) {
    return (int16_t)read_u16_le(src);
}

static int16_t float_to_i16_clamped(float val) {
    if (val > 32767.0f) {
        return 32767;
    }
    if (val < -32768.0f) {
        return -32768;
    }
    return (int16_t)((val >= 0.0f) ? (val + 0.5f) : (val - 0.5f));
}

static float ramp_towards(float curr, float target, float max_rate, float dt) {
    float max_step = max_rate * dt;
    float delta = target - curr;
    if (delta > max_step) {
        return curr + max_step;
    }
    if (delta < -max_step) {
        return curr - max_step;
    }
    return target;
}

/* -------------------------------------------------------------------------- */
/* CRC16-CCITT (Poly 0x1021, Init 0xFFFF, MSB-first, no final XOR)            */
/* -------------------------------------------------------------------------- */

uint16_t hydbot_crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = HYDBOT_CRC16_INIT;
    size_t i;
    uint8_t bit;

    if (data == NULL) {
        return crc;
    }

    for (i = 0u; i < len; ++i) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8u);
        for (bit = 0u; bit < 8u; ++bit) {
            if ((crc & 0x8000u) != 0u) {
                crc = (uint16_t)((crc << 1u) ^ HYDBOT_CRC16_POLY);
            } else {
                crc = (uint16_t)(crc << 1u);
            }
        }
    }
    return crc;
}

/* -------------------------------------------------------------------------- */
/* Binary UART Command & Telemetry Framing                                    */
/* -------------------------------------------------------------------------- */

size_t hydbot_encode_command_frame(
    const HydbotCommandPacket *cmd,
    uint8_t *out_buf,
    size_t out_cap
) {
    uint16_t crc;
    if (cmd == NULL || out_buf == NULL || out_cap < HYDBOT_CMD_FRAME_SIZE) {
        return 0u;
    }

    out_buf[0]  = HYDBOT_SOF_HI;
    out_buf[1]  = HYDBOT_SOF_LO;
    out_buf[2]  = HYDBOT_MSG_CMD;
    out_buf[3]  = HYDBOT_CMD_PAYLOAD_LEN;
    write_u16_le(&out_buf[4],  cmd->seq);
    write_i16_le(&out_buf[6],  cmd->cmd_v_mmps);
    write_i16_le(&out_buf[8],  cmd->cmd_omega_mradps);
    write_i16_le(&out_buf[10], cmd->cmd_vy_mmps);
    out_buf[12] = cmd->bay_lock_mask;
    out_buf[13] = cmd->chime_id;
    out_buf[14] = cmd->flags;
    out_buf[15] = cmd->reserved;

    crc = hydbot_crc16_ccitt(out_buf, HYDBOT_CMD_FRAME_SIZE - 2u);
    write_u16_le(&out_buf[16], crc);
    return HYDBOT_CMD_FRAME_SIZE;
}

bool hydbot_decode_command_frame(
    const uint8_t *frame,
    size_t len,
    HydbotCommandPacket *out_cmd
) {
    uint16_t expected_crc;
    uint16_t wire_crc;

    if (frame == NULL || out_cmd == NULL || len != HYDBOT_CMD_FRAME_SIZE) {
        return false;
    }
    if (frame[0] != HYDBOT_SOF_HI || frame[1] != HYDBOT_SOF_LO) {
        return false;
    }
    if (frame[2] != HYDBOT_MSG_CMD || frame[3] != HYDBOT_CMD_PAYLOAD_LEN) {
        return false;
    }

    expected_crc = hydbot_crc16_ccitt(frame, HYDBOT_CMD_FRAME_SIZE - 2u);
    wire_crc = read_u16_le(&frame[16]);
    if (expected_crc != wire_crc) {
        return false;
    }

    out_cmd->seq              = read_u16_le(&frame[4]);
    out_cmd->cmd_v_mmps       = read_i16_le(&frame[6]);
    out_cmd->cmd_omega_mradps = read_i16_le(&frame[8]);
    out_cmd->cmd_vy_mmps      = read_i16_le(&frame[10]);
    out_cmd->bay_lock_mask    = frame[12];
    out_cmd->chime_id         = frame[13];
    out_cmd->flags            = frame[14];
    out_cmd->reserved         = frame[15];
    return true;
}

size_t hydbot_encode_telemetry_frame(
    const HydbotTelemetryPacket *telem,
    uint8_t *out_buf,
    size_t out_cap
) {
    uint16_t crc;
    size_t i;

    if (telem == NULL || out_buf == NULL || out_cap < HYDBOT_TELEM_FRAME_SIZE) {
        return 0u;
    }

    out_buf[0]  = HYDBOT_SOF_HI;
    out_buf[1]  = HYDBOT_SOF_LO;
    out_buf[2]  = HYDBOT_MSG_TELEM;
    out_buf[3]  = HYDBOT_TELEM_PAYLOAD_LEN;
    write_u16_le(&out_buf[4],  telem->seq);
    out_buf[6]  = telem->safety_state;
    out_buf[7]  = telem->dead_ultra_mask;
    write_u16_le(&out_buf[8],  telem->fault_flags);
    write_i16_le(&out_buf[10], telem->applied_v_mmps);
    write_i16_le(&out_buf[12], telem->applied_omega_mradps);
    write_u16_le(&out_buf[14], telem->min_active_ultra_mm);
    write_u16_le(&out_buf[16], telem->max_cliff_mm);
    write_u16_le(&out_buf[18], telem->batt_mv);
    write_i16_le(&out_buf[20], telem->motor_temp_dc);
    write_u16_le(&out_buf[22], telem->reaction_time_us);

    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        write_i16_le(&out_buf[24u + 2u * i], telem->steer_mrad[i]);
        write_i16_le(&out_buf[32u + 2u * i], telem->wheel_mradps[i]);
    }

    crc = hydbot_crc16_ccitt(out_buf, HYDBOT_TELEM_FRAME_SIZE - 2u);
    write_u16_le(&out_buf[40], crc);
    return HYDBOT_TELEM_FRAME_SIZE;
}

bool hydbot_decode_telemetry_frame(
    const uint8_t *frame,
    size_t len,
    HydbotTelemetryPacket *out_telem
) {
    uint16_t expected_crc;
    uint16_t wire_crc;
    size_t i;

    if (frame == NULL || out_telem == NULL || len != HYDBOT_TELEM_FRAME_SIZE) {
        return false;
    }
    if (frame[0] != HYDBOT_SOF_HI || frame[1] != HYDBOT_SOF_LO) {
        return false;
    }
    if (frame[2] != HYDBOT_MSG_TELEM || frame[3] != HYDBOT_TELEM_PAYLOAD_LEN) {
        return false;
    }

    expected_crc = hydbot_crc16_ccitt(frame, HYDBOT_TELEM_FRAME_SIZE - 2u);
    wire_crc = read_u16_le(&frame[40]);
    if (expected_crc != wire_crc) {
        return false;
    }

    out_telem->seq                  = read_u16_le(&frame[4]);
    out_telem->safety_state         = frame[6];
    out_telem->dead_ultra_mask      = frame[7];
    out_telem->fault_flags          = read_u16_le(&frame[8]);
    out_telem->applied_v_mmps       = read_i16_le(&frame[10]);
    out_telem->applied_omega_mradps = read_i16_le(&frame[12]);
    out_telem->min_active_ultra_mm  = read_u16_le(&frame[14]);
    out_telem->max_cliff_mm         = read_u16_le(&frame[16]);
    out_telem->batt_mv              = read_u16_le(&frame[18]);
    out_telem->motor_temp_dc        = read_i16_le(&frame[20]);
    out_telem->reaction_time_us     = read_u16_le(&frame[22]);

    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        out_telem->steer_mrad[i]   = read_i16_le(&frame[24u + 2u * i]);
        out_telem->wheel_mradps[i] = read_i16_le(&frame[32u + 2u * i]);
    }
    return true;
}

void hydbot_uart_parser_init(HydbotUartParser *parser) {
    if (parser == NULL) {
        return;
    }
    memset(parser, 0, sizeof(*parser));
}

bool hydbot_uart_parser_feed(
    HydbotUartParser *parser,
    uint8_t byte,
    HydbotCommandPacket *out_cmd
) {
    if (parser == NULL || out_cmd == NULL) {
        return false;
    }

    if (parser->idx == 0u) {
        if (byte == HYDBOT_SOF_HI) {
            parser->buf[0] = byte;
            parser->idx = 1u;
        }
        return false;
    }

    if (parser->idx == 1u) {
        if (byte == HYDBOT_SOF_LO) {
            parser->buf[1] = byte;
            parser->idx = 2u;
        } else if (byte == HYDBOT_SOF_HI) {
            parser->buf[0] = byte;
            parser->idx = 1u;
        } else {
            parser->idx = 0u;
            parser->rx_framing_err_count++;
        }
        return false;
    }

    if (parser->idx == 2u) {
        if (byte != HYDBOT_MSG_CMD) {
            parser->idx = (byte == HYDBOT_SOF_HI) ? 1u : 0u;
            if (parser->idx == 1u) {
                parser->buf[0] = HYDBOT_SOF_HI;
            }
            parser->rx_framing_err_count++;
            return false;
        }
        parser->buf[2] = byte;
        parser->idx = 3u;
        return false;
    }

    if (parser->idx == 3u) {
        if (byte != HYDBOT_CMD_PAYLOAD_LEN) {
            parser->idx = (byte == HYDBOT_SOF_HI) ? 1u : 0u;
            if (parser->idx == 1u) {
                parser->buf[0] = HYDBOT_SOF_HI;
            }
            parser->rx_framing_err_count++;
            return false;
        }
        parser->buf[3] = byte;
        parser->idx = 4u;
        return false;
    }

    parser->buf[parser->idx++] = byte;
    if (parser->idx >= HYDBOT_CMD_FRAME_SIZE) {
        bool ok = hydbot_decode_command_frame(parser->buf, HYDBOT_CMD_FRAME_SIZE, out_cmd);
        parser->idx = 0u;
        if (ok) {
            parser->rx_ok_count++;
            return true;
        }
        parser->rx_crc_err_count++;
    }
    return false;
}

/* -------------------------------------------------------------------------- */
/* Zero-Scrub 4-Wheel Steering (4WS) Inverse Kinematics                       */
/* Exact numerical match to sim_core/mujoco_env.py::compute_4ws_wheel_commands*/
/* -------------------------------------------------------------------------- */

void hydbot_compute_4ws_targets(
    float v_mps,
    float omega_radps,
    float vy_mps,
    const float *current_steer_rad,
    Hydbot4wsTargets *out
) {
    static const float wheel_x[HYDBOT_WHEEL_COUNT] = {
        +0.5f * HYDBOT_WHEELBASE_M,
        +0.5f * HYDBOT_WHEELBASE_M,
        -0.5f * HYDBOT_WHEELBASE_M,
        -0.5f * HYDBOT_WHEELBASE_M
    };
    static const float wheel_y[HYDBOT_WHEEL_COUNT] = {
        +0.5f * HYDBOT_TRACK_WIDTH_M,
        -0.5f * HYDBOT_TRACK_WIDTH_M,
        +0.5f * HYDBOT_TRACK_WIDTH_M,
        -0.5f * HYDBOT_TRACK_WIDTH_M
    };
    size_t i;

    if (out == NULL) {
        return;
    }

    if (fabsf(v_mps) < 1e-4f && fabsf(vy_mps) < 1e-4f && fabsf(omega_radps) < 1e-4f) {
        for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
            float hold = (current_steer_rad != NULL) ? current_steer_rad[i] : 0.0f;
            out->steer_rad[i] = clampf(hold, -HYDBOT_MAX_STEER_RAD, HYDBOT_MAX_STEER_RAD);
            out->wheel_omega_radps[i] = 0.0f;
            out->wheel_speed_mps[i] = 0.0f;
        }
        out->mode = HYDBOT_4WS_IDLE;
        return;
    }

    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        float vx_i = v_mps  - omega_radps * wheel_y[i];
        float vy_i = vy_mps + omega_radps * wheel_x[i];
        float mag  = hypotf(vx_i, vy_i);
        float delta;
        float signed_v;
        float omega_w;

        if (mag < 1e-6f) {
            delta = 0.0f;
            signed_v = 0.0f;
        } else {
            float raw_ang = atan2f(vy_i, vx_i);
            /* Keep steering angle within [-pi/2, +pi/2] by reversing hub drive */
            if (raw_ang > HYDBOT_HALF_PI_F) {
                delta = raw_ang - HYDBOT_PI_F;
                signed_v = -mag;
            } else if (raw_ang < -HYDBOT_HALF_PI_F) {
                delta = raw_ang + HYDBOT_PI_F;
                signed_v = -mag;
            } else {
                delta = raw_ang;
                signed_v = +mag;
            }
        }

        delta = clampf(delta, -HYDBOT_MAX_STEER_RAD, HYDBOT_MAX_STEER_RAD);

        /* Cosine steer-alignment gating eliminates lateral scrub on marble/granite */
        if (current_steer_rad != NULL) {
            float err = fabsf(delta - current_steer_rad[i]);
            if (err > 0.18f) {
                float clamped_err = (err < HYDBOT_HALF_PI_F) ? err : HYDBOT_HALF_PI_F;
                float align_scale = cosf(clamped_err);
                if (align_scale < 0.08f) {
                    align_scale = 0.08f;
                }
                signed_v *= align_scale;
            }
        }

        omega_w = clampf(
            signed_v / HYDBOT_WHEEL_RADIUS_M,
            -HYDBOT_MAX_WHEEL_OMEGA_RADPS,
            HYDBOT_MAX_WHEEL_OMEGA_RADPS
        );

        out->steer_rad[i]         = delta;
        out->wheel_omega_radps[i] = omega_w;
        out->wheel_speed_mps[i]   = omega_w * HYDBOT_WHEEL_RADIUS_M;
    }

    if (fabsf(vy_mps) > 1e-3f) {
        out->mode = HYDBOT_4WS_CRAB;
    } else if (fabsf(v_mps) < 0.03f && fabsf(omega_radps) >= 1e-4f) {
        out->mode = HYDBOT_4WS_IN_PLACE_PIVOT;
    } else if (fabsf(omega_radps) < 1e-4f) {
        out->mode = (v_mps < 0.0f) ? HYDBOT_4WS_REVERSE : HYDBOT_4WS_STRAIGHT;
    } else {
        out->mode = HYDBOT_4WS_ACKERMANN;
    }
}

/* -------------------------------------------------------------------------- */
/* Ultrasonic Filtering & Dead-Sensor Fault Isolation                         */
/* -------------------------------------------------------------------------- */

static void update_ultrasonics(
    HydbotSafetyState *s,
    const uint16_t raw_mm[HYDBOT_ULTRA_COUNT]
) {
    size_t i;

    for (i = 0u; i < HYDBOT_ULTRA_COUNT; ++i) {
        uint16_t raw = raw_mm[i];
        bool is_fault_sample = (raw < HYDBOT_ULTRA_MIN_VALID_MM) ||
                               (raw == HYDBOT_ULTRA_DISCONNECT_MM);

        if (is_fault_sample) {
            if (s->ultra_bad_streak[i] < 255u) {
                s->ultra_bad_streak[i]++;
            }
            s->ultra_good_streak[i] = 0u;
            if (s->ultra_bad_streak[i] >= HYDBOT_ULTRA_DEAD_TICKS) {
                s->dead_ultra_mask |= (uint8_t)(1u << i);
            }
            /* Do NOT push 0 mm or 0xFFFF fault readings into the median filter! */
        } else {
            uint16_t clamped = (raw > HYDBOT_ULTRA_MAX_RANGE_MM)
                                   ? HYDBOT_ULTRA_MAX_RANGE_MM
                                   : raw;
            s->ultra_bad_streak[i] = 0u;
            if (s->ultra_good_streak[i] < 255u) {
                s->ultra_good_streak[i]++;
            }
            if (s->ultra_good_streak[i] >= HYDBOT_ULTRA_RECOVER_TICKS) {
                s->dead_ultra_mask &= (uint8_t)(~(1u << i));
            }

            s->ultra_hist[i][s->ultra_hist_idx[i]] = clamped;
            s->ultra_hist_idx[i] = (uint8_t)((s->ultra_hist_idx[i] + 1u) % 3u);
            if (s->ultra_hist_count[i] < 3u) {
                s->ultra_hist_count[i]++;
            }

            if (s->ultra_hist_count[i] == 1u) {
                s->ultra_filtered_mm[i] = clamped;
            } else if (s->ultra_hist_count[i] == 2u) {
                /* Conservative min of 2 samples during first 4 ms startup */
                uint16_t a = s->ultra_hist[i][0];
                uint16_t b = s->ultra_hist[i][1];
                s->ultra_filtered_mm[i] = (a < b) ? a : b;
            } else {
                s->ultra_filtered_mm[i] = median3_u16(
                    s->ultra_hist[i][0],
                    s->ultra_hist[i][1],
                    s->ultra_hist[i][2]
                );
            }
        }
    }
}

/**
 * Compute effective obstacle distance along the active travel direction,
 * automatically isolating dead ultrasonic transducers and projecting adjacent
 * ±30 deg wing beams with cos(30 deg) when the center beam is dead.
 */
static uint16_t evaluate_directional_ultra(
    const HydbotSafetyState *s,
    float cmd_v_mps,
    bool *all_dir_dead_out
) {
    uint8_t center_idx;
    uint8_t wing_l_idx;
    uint8_t wing_r_idx;
    bool c_dead;
    bool l_dead;
    bool r_dead;
    uint16_t eff_mm = HYDBOT_ULTRA_MAX_RANGE_MM;

    *all_dir_dead_out = false;

    if (fabsf(cmd_v_mps) < 0.01f) {
        /* Stationary or pure pivot: return minimum of all healthy bumper beams */
        size_t i;
        uint8_t healthy_cnt = 0u;
        for (i = 0u; i < HYDBOT_ULTRA_COUNT; ++i) {
            if ((s->dead_ultra_mask & (uint8_t)(1u << i)) == 0u) {
                healthy_cnt++;
                if (s->ultra_filtered_mm[i] < eff_mm) {
                    eff_mm = s->ultra_filtered_mm[i];
                }
            }
        }
        if (healthy_cnt == 0u) {
            *all_dir_dead_out = true;
            return 0u;
        }
        return eff_mm;
    }

    if (cmd_v_mps > 0.0f) {
        center_idx = HYDBOT_ULTRA_FRONT_CENTER;
        wing_l_idx = HYDBOT_ULTRA_FRONT_LEFT;
        wing_r_idx = HYDBOT_ULTRA_FRONT_RIGHT;
    } else {
        center_idx = HYDBOT_ULTRA_REAR_CENTER;
        wing_l_idx = HYDBOT_ULTRA_REAR_LEFT;
        wing_r_idx = HYDBOT_ULTRA_REAR_RIGHT;
    }

    c_dead = ((s->dead_ultra_mask & (uint8_t)(1u << center_idx)) != 0u);
    l_dead = ((s->dead_ultra_mask & (uint8_t)(1u << wing_l_idx)) != 0u);
    r_dead = ((s->dead_ultra_mask & (uint8_t)(1u << wing_r_idx)) != 0u);

    if (c_dead && l_dead && r_dead) {
        /* Total directional ultrasonic loss -> fail-safe halt */
        *all_dir_dead_out = true;
        return 0u;
    }

    if (!c_dead) {
        eff_mm = s->ultra_filtered_mm[center_idx];
        if (!l_dead && s->ultra_filtered_mm[wing_l_idx] < eff_mm) {
            eff_mm = s->ultra_filtered_mm[wing_l_idx];
        }
        if (!r_dead && s->ultra_filtered_mm[wing_r_idx] < eff_mm) {
            eff_mm = s->ultra_filtered_mm[wing_r_idx];
        }
    } else {
        /*
         * Center transducer dead & isolated! Project healthy adjacent +/-30 deg
         * wings by cos(30 deg) = 0.866 so flat frameless glass perpendicular to
         * the robot triggers at the exact true forward distance without false stops.
         */
        uint16_t wing_min = HYDBOT_ULTRA_MAX_RANGE_MM;
        if (!l_dead && s->ultra_filtered_mm[wing_l_idx] < wing_min) {
            wing_min = s->ultra_filtered_mm[wing_l_idx];
        }
        if (!r_dead && s->ultra_filtered_mm[wing_r_idx] < wing_min) {
            wing_min = s->ultra_filtered_mm[wing_r_idx];
        }
        eff_mm = (uint16_t)((float)wing_min * HYDBOT_ULTRA_WING_COS30 + 0.5f);
    }

    return eff_mm;
}

/* -------------------------------------------------------------------------- */
/* Core Safety Shield State Machine (500 Hz / 2 ms Deterministic Tick)        */
/* -------------------------------------------------------------------------- */

void hydbot_safety_init(HydbotSafetyState *state) {
    size_t i;
    if (state == NULL) {
        return;
    }
    memset(state, 0, sizeof(*state));
    for (i = 0u; i < HYDBOT_ULTRA_COUNT; ++i) {
        state->ultra_filtered_mm[i] = HYDBOT_ULTRA_MAX_RANGE_MM;
    }
    state->min_active_ultra_mm = HYDBOT_ULTRA_MAX_RANGE_MM;
    state->last_batt_mv = HYDBOT_BATT_NOMINAL_MV;
    state->mode = HYDBOT_STATE_STOP_WATCHDOG;
}

void hydbot_safety_on_command(HydbotSafetyState *state, const HydbotCommandPacket *cmd) {
    if (state == NULL || cmd == NULL) {
        return;
    }
    state->last_cmd = *cmd;
    state->last_jetson_rx_ms = state->uptime_ms;
    state->has_received_cmd = true;
}

void hydbot_safety_tick(
    HydbotSafetyState *state,
    const HydbotSensorSnapshot *sensors,
    HydbotActuatorOutput *out
) {
    uint16_t active_faults = HYDBOT_FAULT_NONE;
    uint16_t max_cliff = 0u;
    uint8_t  max_cliff_idx = 0u;
    float    max_temp = -40.0f;
    float    req_v = 0.0f;
    float    req_omega = 0.0f;
    float    req_vy = 0.0f;
    float    target_v = 0.0f;
    float    target_omega = 0.0f;
    float    target_vy = 0.0f;
    bool     all_dir_ultra_dead = false;
    bool     clear_req = false;
    bool     estop_active;
    bool     cliff_breach_now;
    bool     tip_breach_now;
    bool     watchdog_expired;
    bool     drive_contactor_ok = true;
    bool     hard_stop = false;
    bool     smooth_halt = false;
    size_t   i;

    if (state == NULL || sensors == NULL || out == NULL) {
        return;
    }

    state->uptime_ms += HYDBOT_TICK_MS;
    if (sensors->has_current_steer) {
        for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
            state->last_steer_rad[i] = sensors->current_steer_rad[i];
        }
    }

    /* 1. Physical NC E-Stop Check (instant 1-tick = 2.0 ms firmware cutoff) */
    estop_active = !sensors->estop_nc_closed;
    if (estop_active) {
        if ((state->latched_faults & HYDBOT_FAULT_ESTOP) == 0u) {
            state->last_reaction_us = HYDBOT_TICK_MS * 1000u; /* 2000 us */
        }
        state->latched_faults |= HYDBOT_FAULT_ESTOP;
    }

    /* 2. Downward VL53L4CD Cliff ToF Check (2-sample = 4.0 ms debounce) */
    for (i = 0u; i < HYDBOT_CLIFF_COUNT; ++i) {
        if (sensors->cliff_mm[i] > max_cliff) {
            max_cliff = sensors->cliff_mm[i];
            max_cliff_idx = (uint8_t)i;
        }
    }
    state->max_cliff_mm = max_cliff;
    cliff_breach_now = (max_cliff > HYDBOT_CLIFF_THRESHOLD_MM);
    if (cliff_breach_now) {
        if (state->cliff_breach_streak < 255u) {
            state->cliff_breach_streak++;
        }
        state->cliff_safe_streak = 0u;
        if (state->cliff_breach_streak >= HYDBOT_CLIFF_DEBOUNCE_TICKS) {
            if ((state->latched_faults & HYDBOT_FAULT_CLIFF_DROP) == 0u) {
                state->last_reaction_us = (uint16_t)(HYDBOT_CLIFF_DEBOUNCE_TICKS * HYDBOT_TICK_MS * 1000u);
                state->cliff_trigger_idx = max_cliff_idx;
            }
            state->latched_faults |= HYDBOT_FAULT_CLIFF_DROP;
        }
    } else {
        state->cliff_breach_streak = 0u;
        if (max_cliff <= HYDBOT_CLIFF_RESET_HYST_MM) {
            if (state->cliff_safe_streak < 255u) {
                state->cliff_safe_streak++;
            }
        } else {
            state->cliff_safe_streak = 0u;
        }
    }

    /* 3. IMU Tip-Over Guard (|pitch| > 26 deg or |roll| > 24 deg, 4.0 ms debounce) */
    tip_breach_now = (fabsf(sensors->imu_pitch_deg) > HYDBOT_MAX_PITCH_DEG) ||
                     (fabsf(sensors->imu_roll_deg) > HYDBOT_MAX_ROLL_DEG);
    if (tip_breach_now) {
        if (state->tip_breach_streak < 255u) {
            state->tip_breach_streak++;
        }
        state->tip_safe_streak = 0u;
        if (state->tip_breach_streak >= HYDBOT_TIP_DEBOUNCE_TICKS) {
            if ((state->latched_faults & HYDBOT_FAULT_TIP_OVER) == 0u) {
                state->last_reaction_us = (uint16_t)(HYDBOT_TIP_DEBOUNCE_TICKS * HYDBOT_TICK_MS * 1000u);
            }
            state->latched_faults |= HYDBOT_FAULT_TIP_OVER;
        }
    } else {
        state->tip_breach_streak = 0u;
        if (fabsf(sensors->imu_pitch_deg) <= HYDBOT_TIP_RESET_PITCH_DEG &&
            fabsf(sensors->imu_roll_deg) <= HYDBOT_TIP_RESET_ROLL_DEG) {
            if (state->tip_safe_streak < 255u) {
                state->tip_safe_streak++;
            }
        } else {
            state->tip_safe_streak = 0u;
        }
    }

    /* 4. Motor Thermal Guard (> 68 C derate 60%, > 82 C latch halt) */
    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        if (sensors->motor_temp_c[i] > max_temp) {
            max_temp = sensors->motor_temp_c[i];
        }
    }
    state->max_motor_temp_c = max_temp;
    if (max_temp > HYDBOT_MOTOR_TEMP_HALT_C) {
        if ((state->latched_faults & HYDBOT_FAULT_MOTOR_OVERTEMP) == 0u) {
            state->last_reaction_us = HYDBOT_TICK_MS * 1000u;
        }
        state->latched_faults |= HYDBOT_FAULT_MOTOR_OVERTEMP;
        state->thermal_derate_active = true;
    } else if (max_temp > HYDBOT_MOTOR_TEMP_DERATE_C) {
        state->thermal_derate_active = true;
    } else if (max_temp <= HYDBOT_MOTOR_TEMP_DERATE_CLR_C) {
        state->thermal_derate_active = false;
    }
    if (state->thermal_derate_active) {
        active_faults |= HYDBOT_FAULT_MOTOR_DERATE;
    }

    /* 5. 15S LiFePO4 Battery Low-Voltage Cutoff (< 43.2 V / 43200 mV) */
    state->last_batt_mv = sensors->batt_mv;
    if (sensors->batt_mv < HYDBOT_BATT_WARN_MV) {
        active_faults |= HYDBOT_FAULT_BATT_LOW_WARN;
    }
    if (sensors->batt_mv < HYDBOT_BATT_CUTOFF_MV) {
        if (state->batt_uv_streak < 255u) {
            state->batt_uv_streak++;
        }
        if (state->batt_uv_streak >= HYDBOT_BATT_DEBOUNCE_TICKS) {
            if ((state->latched_faults & HYDBOT_FAULT_BATT_UNDERVOLT) == 0u) {
                state->last_reaction_us = (uint16_t)(HYDBOT_BATT_DEBOUNCE_TICKS * HYDBOT_TICK_MS * 1000u);
            }
            state->latched_faults |= HYDBOT_FAULT_BATT_UNDERVOLT;
        }
    } else {
        state->batt_uv_streak = 0u;
    }

    /* 6. Explicit Latched-Fault Clear Request (only when physical hazard cleared!) */
    clear_req = state->has_received_cmd &&
                ((state->last_cmd.flags & HYDBOT_CMD_FLAG_CLEAR_LATCH) != 0u);
    if (clear_req) {
        if (!estop_active) {
            state->latched_faults &= (uint16_t)(~HYDBOT_FAULT_ESTOP);
        }
        if (state->cliff_safe_streak >= HYDBOT_CLIFF_RECOVER_TICKS) {
            state->latched_faults &= (uint16_t)(~HYDBOT_FAULT_CLIFF_DROP);
        }
        if (state->tip_safe_streak >= HYDBOT_CLIFF_RECOVER_TICKS) {
            state->latched_faults &= (uint16_t)(~HYDBOT_FAULT_TIP_OVER);
        }
        if (max_temp <= HYDBOT_MOTOR_TEMP_HALT_CLR_C) {
            state->latched_faults &= (uint16_t)(~HYDBOT_FAULT_MOTOR_OVERTEMP);
        }
        if (sensors->batt_mv >= HYDBOT_BATT_RECOVER_MV) {
            state->latched_faults &= (uint16_t)(~HYDBOT_FAULT_BATT_UNDERVOLT);
        }
        /* Consume one-shot reset flag so a stale packet cannot repeatedly auto-clear */
        state->last_cmd.flags &= (uint8_t)(~HYDBOT_CMD_FLAG_CLEAR_LATCH);
    }

    active_faults |= state->latched_faults;

    /* 7. Update 8x Ultrasonic Bumper Array + Dead-Sensor Isolation */
    update_ultrasonics(state, sensors->ultra_mm);
    if (state->dead_ultra_mask != 0u) {
        active_faults |= HYDBOT_FAULT_ULTRA_SENSOR_DEAD;
    }

    /* 8. Jetson Heartbeat Watchdog (> 120 ms silence -> smooth controlled halt) */
    watchdog_expired = (!state->has_received_cmd) ||
                       ((state->uptime_ms - state->last_jetson_rx_ms) > HYDBOT_WATCHDOG_TIMEOUT_MS);
    if (watchdog_expired) {
        active_faults |= HYDBOT_FAULT_WATCHDOG_TIMEOUT;
    } else {
        req_v     = clampf((float)state->last_cmd.cmd_v_mmps * 0.001f,
                           -HYDBOT_MAX_SPEED_MPS, HYDBOT_MAX_SPEED_MPS);
        req_omega = clampf((float)state->last_cmd.cmd_omega_mradps * 0.001f,
                           -HYDBOT_MAX_OMEGA_RADPS, HYDBOT_MAX_OMEGA_RADPS);
        req_vy    = clampf((float)state->last_cmd.cmd_vy_mmps * 0.001f,
                           -HYDBOT_MAX_VY_MPS, HYDBOT_MAX_VY_MPS);
    }

    /* Evaluate active directional ultrasonic distance (with dead-beam isolation) */
    state->min_active_ultra_mm = evaluate_directional_ultra(state, req_v, &all_dir_ultra_dead);
    if (all_dir_ultra_dead) {
        active_faults |= HYDBOT_FAULT_ULTRA_ARRAY_LOSS;
    }

    /* 9. Arbitration & Safety Priority Hierarchy */
    if ((state->latched_faults & HYDBOT_LATCHED_FAULTS_MASK) != 0u) {
        /* Priority 1: Critical latched life-safety fault -> instant stop */
        hard_stop = true;
        target_v = 0.0f;
        target_omega = 0.0f;
        target_vy = 0.0f;
        state->mode = HYDBOT_STATE_FAULT_LATCHED;

        /* De-energize 48V drive contactor on E-stop, tip-over, or battery cutoff;
         * keep 48V bus active on cliff drop / overtemp so regenerative hill-hold locks wheels! */
        if ((state->latched_faults & (HYDBOT_FAULT_ESTOP |
                                      HYDBOT_FAULT_TIP_OVER |
                                      HYDBOT_FAULT_BATT_UNDERVOLT)) != 0u) {
            drive_contactor_ok = false;
        }
    } else if (watchdog_expired) {
        /* Priority 2: Jetson heartbeat silent > 120 ms -> smooth ramp to zero */
        smooth_halt = true;
        target_v = 0.0f;
        target_omega = 0.0f;
        target_vy = 0.0f;
        state->mode = HYDBOT_STATE_STOP_WATCHDOG;
    } else if (all_dir_ultra_dead) {
        /* Priority 3: All directional ultrasonics failed -> fail-safe halt */
        hard_stop = true;
        target_v = 0.0f;
        target_omega = 0.0f;
        target_vy = 0.0f;
        state->mode = HYDBOT_STATE_STOP_OBSTACLE;
    } else {
        /* Priority 4: Ultrasonic progressive slowdown (< 1.40 m) & hard stop (< 0.72 m) */
        target_v     = req_v;
        target_omega = req_omega;
        target_vy    = req_vy;
        state->mode  = HYDBOT_STATE_OK;

        if (fabsf(req_v) >= 0.01f) {
            if (state->min_active_ultra_mm < HYDBOT_ULTRA_STOP_MM) {
                /* Frameless glass or close obstacle < 0.72 m -> hard emergency stop! */
                if ((state->fault_flags & HYDBOT_FAULT_ULTRA_OBS_STOP) == 0u) {
                    /* Median-3 filter settles on sample 2 -> 4.0 ms (4000 us) reaction */
                    state->last_reaction_us = 2u * HYDBOT_TICK_MS * 1000u;
                }
                active_faults |= HYDBOT_FAULT_ULTRA_OBS_STOP;
                hard_stop = true;
                target_v = 0.0f;
                target_omega = 0.0f;
                target_vy = 0.0f;
                state->mode = HYDBOT_STATE_STOP_OBSTACLE;
            } else if (state->min_active_ultra_mm < HYDBOT_ULTRA_SLOWDOWN_MM) {
                /* Smooth linear speed envelope between 0.72 m and 1.40 m */
                float span = (float)(HYDBOT_ULTRA_SLOWDOWN_MM - HYDBOT_ULTRA_STOP_MM);
                float ratio = (float)(state->min_active_ultra_mm - HYDBOT_ULTRA_STOP_MM) / span;
                float v_cap = HYDBOT_MAX_SPEED_MPS * ratio;
                float scaled_v = req_v * ratio;
                if (fabsf(scaled_v) > v_cap) {
                    scaled_v = (scaled_v >= 0.0f) ? v_cap : -v_cap;
                }
                target_v = scaled_v;
                active_faults |= HYDBOT_FAULT_ULTRA_SLOWDOWN;
                state->mode = HYDBOT_STATE_SLOWDOWN;
            }
        }

        /* Side clearance guard during pure pivot or crab */
        if (!hard_stop && (fabsf(req_vy) > 0.01f || (fabsf(req_v) < 0.03f && fabsf(req_omega) > 0.01f))) {
            bool sl_ok = ((state->dead_ultra_mask & (1u << HYDBOT_ULTRA_SIDE_LEFT)) == 0u);
            bool sr_ok = ((state->dead_ultra_mask & (1u << HYDBOT_ULTRA_SIDE_RIGHT)) == 0u);
            if ((sl_ok && state->ultra_filtered_mm[HYDBOT_ULTRA_SIDE_LEFT] < HYDBOT_ULTRA_SIDE_GUARD_MM) ||
                (sr_ok && state->ultra_filtered_mm[HYDBOT_ULTRA_SIDE_RIGHT] < HYDBOT_ULTRA_SIDE_GUARD_MM)) {
                target_vy = 0.0f;
                target_omega *= 0.25f;
            }
        }

        /* Priority 5: Motor thermal derating (> 68 C -> cap speed to 60%) */
        if (!hard_stop && state->thermal_derate_active) {
            float max_derated_v = HYDBOT_MAX_SPEED_MPS * HYDBOT_MOTOR_DERATE_SCALE;
            float scaled_v = target_v * HYDBOT_MOTOR_DERATE_SCALE;
            target_v = clampf(scaled_v, -max_derated_v, max_derated_v);
            target_omega *= HYDBOT_MOTOR_DERATE_SCALE;
            target_vy *= HYDBOT_MOTOR_DERATE_SCALE;
            if (state->mode == HYDBOT_STATE_OK) {
                state->mode = HYDBOT_STATE_DERATED;
            }
        }
    }

    /* 10. Apply Velocity Update (instant zero on hard stop; smooth ramp on watchdog) */
    if (hard_stop) {
        state->curr_v_mps     = 0.0f;
        state->curr_omega_radps = 0.0f;
        state->curr_vy_mps    = 0.0f;
    } else if (smooth_halt) {
        state->curr_v_mps = ramp_towards(
            state->curr_v_mps, 0.0f, HYDBOT_SMOOTH_DECEL_MPS2, HYDBOT_TICK_DT_S
        );
        state->curr_omega_radps = ramp_towards(
            state->curr_omega_radps, 0.0f, HYDBOT_SMOOTH_OMEGA_DECEL_RADS2, HYDBOT_TICK_DT_S
        );
        state->curr_vy_mps = ramp_towards(
            state->curr_vy_mps, 0.0f, HYDBOT_SMOOTH_DECEL_MPS2, HYDBOT_TICK_DT_S
        );
    } else {
        state->curr_v_mps       = target_v;
        state->curr_omega_radps = target_omega;
        state->curr_vy_mps      = target_vy;
    }

    /* 11. Compute Zero-Scrub 4WS Targets (hold steering on hard stop / watchdog!) */
    if (hard_stop || smooth_halt) {
        if (fabsf(state->curr_v_mps) < 1e-4f &&
            fabsf(state->curr_omega_radps) < 1e-4f &&
            fabsf(state->curr_vy_mps) < 1e-4f) {
            for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
                out->wheel_targets.steer_rad[i] = clampf(
                    state->last_steer_rad[i], -HYDBOT_MAX_STEER_RAD, HYDBOT_MAX_STEER_RAD
                );
                out->wheel_targets.wheel_omega_radps[i] = 0.0f;
                out->wheel_targets.wheel_speed_mps[i]   = 0.0f;
            }
            out->wheel_targets.mode = HYDBOT_4WS_HILL_HOLD_BRAKE;
        } else {
            hydbot_compute_4ws_targets(
                state->curr_v_mps,
                state->curr_omega_radps,
                state->curr_vy_mps,
                sensors->has_current_steer ? sensors->current_steer_rad : state->last_steer_rad,
                &out->wheel_targets
            );
        }
    } else {
        hydbot_compute_4ws_targets(
            state->curr_v_mps,
            state->curr_omega_radps,
            state->curr_vy_mps,
            sensors->has_current_steer ? sensors->current_steer_rad : NULL,
            &out->wheel_targets
        );
        if (!sensors->has_current_steer) {
            for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
                state->last_steer_rad[i] = out->wheel_targets.steer_rad[i];
            }
        }
    }

    /* 12. Populate Hardware Outputs & Safety Interlocks */
    state->fault_flags = active_faults;

    out->applied_v_mps       = state->curr_v_mps;
    out->applied_omega_radps = state->curr_omega_radps;
    out->applied_vy_mps      = state->curr_vy_mps;
    out->drive_relay_en      = drive_contactor_ok;
    out->emergency_brake     = hard_stop;
    out->active_hill_hold    = hard_stop ||
                               (smooth_halt && fabsf(state->curr_v_mps) < 0.01f);

    /* Cargo bay solenoid interlock: NEVER unlock any locker while moving or under E-stop/tip-over */
    if (!watchdog_expired &&
        fabsf(state->curr_v_mps) <= HYDBOT_BAY_UNLOCK_MAX_V_MPS &&
        fabsf(state->curr_omega_radps) <= HYDBOT_BAY_UNLOCK_MAX_V_MPS &&
        (state->latched_faults & (HYDBOT_FAULT_ESTOP | HYDBOT_FAULT_TIP_OVER)) == 0u) {
        out->bay_unlock_outputs = (uint8_t)(state->last_cmd.bay_lock_mask & 0x07u);
    } else {
        out->bay_unlock_outputs = 0u;
    }

    /* Chime arbitration: escalate to alarm tone (3) on cliff/estop/tip-over */
    if ((state->latched_faults & (HYDBOT_FAULT_ESTOP |
                                  HYDBOT_FAULT_CLIFF_DROP |
                                  HYDBOT_FAULT_TIP_OVER)) != 0u) {
        out->active_chime_id = 3u;
    } else if (!watchdog_expired) {
        out->active_chime_id = state->last_cmd.chime_id;
    } else {
        out->active_chime_id = 0u;
    }

    out->led_headlight_en = state->has_received_cmd &&
                            ((state->last_cmd.flags & HYDBOT_CMD_FLAG_LED_HEADLIGHT) != 0u);
    out->lift_dry_contact_en = (!watchdog_expired) &&
                               (state->latched_faults == 0u) &&
                               ((state->last_cmd.flags & HYDBOT_CMD_FLAG_LIFT_RELAY) != 0u);
}

void hydbot_build_telemetry(
    HydbotSafetyState *state,
    const HydbotActuatorOutput *out,
    HydbotTelemetryPacket *telem
) {
    size_t i;
    if (state == NULL || out == NULL || telem == NULL) {
        return;
    }

    telem->seq                  = state->telem_seq++;
    telem->safety_state         = (uint8_t)state->mode;
    telem->dead_ultra_mask      = state->dead_ultra_mask;
    telem->fault_flags          = state->fault_flags;
    telem->applied_v_mmps       = float_to_i16_clamped(out->applied_v_mps * 1000.0f);
    telem->applied_omega_mradps = float_to_i16_clamped(out->applied_omega_radps * 1000.0f);
    telem->min_active_ultra_mm  = state->min_active_ultra_mm;
    telem->max_cliff_mm         = state->max_cliff_mm;
    telem->batt_mv              = state->last_batt_mv;
    telem->motor_temp_dc        = float_to_i16_clamped(state->max_motor_temp_c * 10.0f);
    telem->reaction_time_us     = state->last_reaction_us;

    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        telem->steer_mrad[i]   = float_to_i16_clamped(out->wheel_targets.steer_rad[i] * 1000.0f);
        telem->wheel_mradps[i] = float_to_i16_clamped(out->wheel_targets.wheel_omega_radps[i] * 1000.0f);
    }
}

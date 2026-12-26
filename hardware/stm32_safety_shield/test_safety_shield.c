/**
 * @file test_safety_shield.c
 * @brief Comprehensive C99 Unit Test Suite for HydBot-4W STM32 Safety Shield
 *
 * Tests all 12 production life-safety, hardware-fault, protocol, and 4WS IK modes:
 *   1. CRC16-CCITT standard vector + binary command/telemetry round-trip + corruption rejection
 *   2. Nominal cruise + moving cargo-bay unlock safety interlock
 *   3. Frameless glass progressive slowdown (< 1.40 m) & < 10 ms hard stop (< 0.72 m)
 *   4. Open staircase cliff 4.0 ms (2-tick) halt, active hill-hold & latch recovery
 *   5. 15 cm unfenced lateral podium curb & open-drain abyss cliff halt
 *   6. Dead ultrasonic #0 fault isolation (no corridor deadlock) + glass backup via wings #1/#2
 *   7. Jetson heartbeat watchdog (> 120 ms) smooth controlled deceleration halt & recovery
 *   8. Physical NC E-stop hardware contactor cutoff (2.0 ms) & latch persistence
 *   9. IMU tip-over pitch (> 26 deg) & roll (> 24 deg) guard
 *  10. Motor thermal derating (> 68 C -> 60% speed cap) & overtemp halt (> 82 C)
 *  11. 15S LiFePO4 low-voltage warning (< 46.5 V) & hard cutoff (< 43.2 V)
 *  12. Exact zero-scrub 4WS inverse kinematics (straight, reverse, Ackermann, ±47.60 deg pivot, crab, slew gating)
 */

#include "safety_shield.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_tests_run = 0;
static int g_tests_passed = 0;

#define ASSERT_TRUE(cond, msg)                                                 \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "  [FAIL] %s (line %d): %s\n",                     \
                    __func__, __LINE__, (msg));                                \
            return 0;                                                          \
        }                                                                      \
    } while (0)

#define ASSERT_NEAR(a, b, tol, msg)                                            \
    do {                                                                       \
        float _diff = fabsf((float)(a) - (float)(b));                          \
        if (_diff > (float)(tol)) {                                            \
            fprintf(stderr, "  [FAIL] %s (line %d): %s (got %.5f, exp %.5f, tol %.5f)\n", \
                    __func__, __LINE__, (msg), (double)(a), (double)(b), (double)(tol));  \
            return 0;                                                          \
        }                                                                      \
    } while (0)

static HydbotSensorSnapshot make_nominal_sensors(void) {
    HydbotSensorSnapshot s;
    size_t i;
    memset(&s, 0, sizeof(s));
    for (i = 0u; i < HYDBOT_ULTRA_COUNT; ++i) {
        s.ultra_mm[i] = 2200u;
    }
    for (i = 0u; i < HYDBOT_CLIFF_COUNT; ++i) {
        s.cliff_mm[i] = 152u; /* Flat granite baseline (~149..161 mm in MuJoCo v5) */
    }
    s.estop_nc_closed = true;
    s.imu_pitch_deg   = 0.5f;
    s.imu_roll_deg    = -0.2f;
    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        s.motor_temp_c[i] = 40.0f;
    }
    s.batt_mv = 49200u; /* Nominal 49.2 V 15S LFP */
    s.has_current_steer = false;
    return s;
}

static HydbotCommandPacket make_cmd(int16_t v_mmps, int16_t omega_mradps, uint16_t seq) {
    HydbotCommandPacket c;
    memset(&c, 0, sizeof(c));
    c.seq              = seq;
    c.cmd_v_mmps       = v_mmps;
    c.cmd_omega_mradps = omega_mradps;
    c.cmd_vy_mmps      = 0;
    c.bay_lock_mask    = 0u;
    c.chime_id         = 0u;
    c.flags            = 0u;
    return c;
}

/* -------------------------------------------------------------------------- */
/* Test 1: CRC16-CCITT, Command/Telemetry Framing & Corruption Rejection      */
/* -------------------------------------------------------------------------- */
static int test_01_protocol_crc_and_corruption(void) {
    const uint8_t std_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    uint16_t crc = hydbot_crc16_ccitt(std_vec, 9u);
    HydbotCommandPacket cmd_in = make_cmd(850, -320, 42u);
    HydbotCommandPacket cmd_out;
    HydbotTelemetryPacket t_in;
    HydbotTelemetryPacket t_out;
    uint8_t cmd_wire[HYDBOT_CMD_FRAME_SIZE];
    uint8_t telem_wire[HYDBOT_TELEM_FRAME_SIZE];
    HydbotUartParser parser;
    uint8_t stream[HYDBOT_CMD_FRAME_SIZE + 6u];
    size_t i;
    bool got_pkt = false;

    ASSERT_TRUE(crc == 0x29B1u, "CRC16-CCITT standard test vector '123456789' must be 0x29B1");

    cmd_in.cmd_vy_mmps = 120;
    cmd_in.bay_lock_mask = 0x05u;
    cmd_in.chime_id = 1u;
    cmd_in.flags = HYDBOT_CMD_FLAG_LED_HEADLIGHT;

    ASSERT_TRUE(hydbot_encode_command_frame(&cmd_in, cmd_wire, sizeof(cmd_wire)) == HYDBOT_CMD_FRAME_SIZE,
                "Command frame encode size must be 18 bytes");
    ASSERT_TRUE(cmd_wire[0] == 0xAAu && cmd_wire[1] == 0x55u, "SOF must be 0xAA 0x55");
    ASSERT_TRUE(hydbot_decode_command_frame(cmd_wire, sizeof(cmd_wire), &cmd_out),
                "Valid command frame must decode");
    ASSERT_TRUE(cmd_out.seq == 42u && cmd_out.cmd_v_mmps == 850 && cmd_out.cmd_omega_mradps == -320 &&
                cmd_out.cmd_vy_mmps == 120 && cmd_out.bay_lock_mask == 0x05u && cmd_out.chime_id == 1u,
                "Decoded command fields must match bit-for-bit");

    /* Flip 1 bit in payload -> must reject! */
    cmd_wire[7] ^= 0x04u;
    ASSERT_TRUE(!hydbot_decode_command_frame(cmd_wire, sizeof(cmd_wire), &cmd_out),
                "1-bit corrupted command frame must be rejected by CRC16");
    cmd_wire[7] ^= 0x04u;

    /* Streaming parser resync across leading noise bytes */
    hydbot_uart_parser_init(&parser);
    stream[0] = 0x00u;
    stream[1] = 0xAAu;
    stream[2] = 0x11u; /* false SOF prefix */
    stream[3] = 0xFFu;
    memcpy(&stream[4], cmd_wire, HYDBOT_CMD_FRAME_SIZE);
    stream[4u + HYDBOT_CMD_FRAME_SIZE] = 0xDEu;
    stream[5u + HYDBOT_CMD_FRAME_SIZE] = 0xADu;

    for (i = 0u; i < sizeof(stream); ++i) {
        if (hydbot_uart_parser_feed(&parser, stream[i], &cmd_out)) {
            got_pkt = true;
        }
    }
    ASSERT_TRUE(got_pkt && parser.rx_ok_count == 1u && parser.rx_crc_err_count == 0u,
                "Streaming parser must resync over garbage bytes and decode valid packet");

    /* Feed corrupted frame into streaming parser -> rx_crc_err_count increments */
    cmd_wire[10] ^= 0x80u;
    got_pkt = false;
    for (i = 0u; i < HYDBOT_CMD_FRAME_SIZE; ++i) {
        if (hydbot_uart_parser_feed(&parser, cmd_wire[i], &cmd_out)) {
            got_pkt = true;
        }
    }
    ASSERT_TRUE(!got_pkt && parser.rx_crc_err_count == 1u,
                "Streaming parser must reject CRC-corrupted packet");

    /* Telemetry 42-byte round-trip + corruption check */
    memset(&t_in, 0, sizeof(t_in));
    t_in.seq = 1234u;
    t_in.safety_state = (uint8_t)HYDBOT_STATE_DERATED;
    t_in.dead_ultra_mask = 0x01u;
    t_in.fault_flags = HYDBOT_FAULT_ULTRA_SENSOR_DEAD | HYDBOT_FAULT_MOTOR_DERATE;
    t_in.applied_v_mmps = 600;
    t_in.applied_omega_mradps = -150;
    t_in.min_active_ultra_mm = 1120u;
    t_in.max_cliff_mm = 160u;
    t_in.batt_mv = 48150u;
    t_in.motor_temp_dc = 715;
    t_in.reaction_time_us = 4000u;
    t_in.steer_mrad[0] = -831;
    t_in.wheel_mradps[3] = 5120;

    ASSERT_TRUE(hydbot_encode_telemetry_frame(&t_in, telem_wire, sizeof(telem_wire)) == HYDBOT_TELEM_FRAME_SIZE,
                "Telemetry frame encode size must be 42 bytes");
    ASSERT_TRUE(hydbot_decode_telemetry_frame(telem_wire, sizeof(telem_wire), &t_out),
                "Valid telemetry frame must decode");
    ASSERT_TRUE(t_out.seq == 1234u && t_out.dead_ultra_mask == 0x01u && t_out.motor_temp_dc == 715 &&
                t_out.steer_mrad[0] == -831 && t_out.wheel_mradps[3] == 5120,
                "Telemetry decoded fields must match bit-for-bit");
    telem_wire[22] ^= 0x01u;
    ASSERT_TRUE(!hydbot_decode_telemetry_frame(telem_wire, sizeof(telem_wire), &t_out),
                "Corrupted telemetry frame must fail CRC16 check");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 2: Nominal Cruise & Moving Cargo-Bay Lock Interlock                   */
/* -------------------------------------------------------------------------- */
static int test_02_nominal_and_cargo_interlock(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(1000, 0, 1u);
    cmd.bay_lock_mask = 0x07u; /* Attempt unlock while driving */

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);

    ASSERT_TRUE(st.mode == HYDBOT_STATE_OK, "Nominal cruise must be STATE_OK");
    ASSERT_TRUE(out.drive_relay_en, "48V drive contactor must be closed");
    ASSERT_NEAR(out.applied_v_mps, 1.00f, 1e-4f, "Commanded 1.0 m/s must pass unattenuated");
    ASSERT_TRUE(out.bay_unlock_outputs == 0u, "Cargo bays MUST stay locked while moving!");

    /* Come to full stop -> bay unlock now allowed */
    cmd = make_cmd(0, 0, 2u);
    cmd.bay_lock_mask = 0x02u; /* Unlock Bay 2 hot-food locker */
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(out.bay_unlock_outputs == 0x02u, "Bay 2 unlock must engage once safely stopped");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 3: Frameless Glass Progressive Slowdown (<1.40m) & <10ms Hard Stop    */
/* -------------------------------------------------------------------------- */
static int test_03_frameless_glass_ultrasonic_stop(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(1000, 0, 1u);
    int t;

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);
    /* Warm up 3-tap median filter on clear corridor (2200 mm) */
    for (t = 0; t < 4; ++t) {
        hydbot_safety_tick(&st, &s, &out);
    }
    ASSERT_NEAR(out.applied_v_mps, 1.00f, 1e-4f, "Clear path should cruise at 1.00 m/s");

    /* Frameless glass enters slowdown zone at 1060 mm (exact midpoint of 720..1400 mm) */
    s.ultra_mm[HYDBOT_ULTRA_FRONT_CENTER] = 1060u;
    for (t = 0; t < 3; ++t) {
        hydbot_safety_on_command(&st, &cmd);
        hydbot_safety_tick(&st, &s, &out);
    }
    ASSERT_TRUE(st.mode == HYDBOT_STATE_SLOWDOWN, "Glass at 1.06 m must enter STATE_SLOWDOWN");
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_ULTRA_SLOWDOWN) != 0u, "Slowdown flag must be set");
    ASSERT_NEAR(out.applied_v_mps, 0.50f, 0.02f, "At 1.06 m midpoint, 1.0 m/s must smoothly slow to ~0.50 m/s");

    /* Frameless glass closes to 620 mm (< 720 mm) -> MUST hard-stop within < 10 ms (4.0 ms!) */
    s.ultra_mm[HYDBOT_ULTRA_FRONT_CENTER] = 620u;
    /* Tick 1 (2 ms): single sample rejected by median-3 spike filter */
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    /* Tick 2 (4 ms): confirmed by median-3 -> INSTANT EMERGENCY STOP! */
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);

    ASSERT_TRUE(st.mode == HYDBOT_STATE_STOP_OBSTACLE, "Glass < 0.72 m must enter STOP_OBSTACLE");
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_ULTRA_OBS_STOP) != 0u, "Obstacle stop flag must be set");
    ASSERT_NEAR(out.applied_v_mps, 0.0f, 1e-5f, "Velocity must be 0.0 m/s on frameless glass stop");
    ASSERT_TRUE(out.emergency_brake && out.active_hill_hold, "Emergency brake & hill-hold must engage");
    ASSERT_TRUE(st.last_reaction_us <= 10000u && st.last_reaction_us == 4000u,
                "Frameless glass reaction latency must be 4.0 ms (< 10 ms)");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 4: Open Staircase 4.0 ms Cliff Halt, Hill-Hold & Latch Recovery       */
/* -------------------------------------------------------------------------- */
static int test_04_open_staircase_cliff_4ms_halt(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(650, 0, 1u);
    int t;

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_NEAR(out.applied_v_mps, 0.65f, 1e-4f, "Approach speed 0.65 m/s before stair edge");

    /* Single 1-tick (2 ms) glitch > 300 mm must NOT false-trip */
    s.cliff_mm[HYDBOT_CLIFF_FL] = 450u;
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_CLIFF_DROP) == 0u,
                "Single 2 ms cliff spike must be debounced");
    s.cliff_mm[HYDBOT_CLIFF_FL] = 152u;
    hydbot_safety_tick(&st, &s, &out);

    /* Real open staircase drop (2328 mm from MuJoCo v5!) for 2 ticks (4.0 ms) */
    s.cliff_mm[HYDBOT_CLIFF_FL] = 2328u;
    hydbot_safety_tick(&st, &s, &out); /* Tick 1 (2 ms) */
    hydbot_safety_tick(&st, &s, &out); /* Tick 2 (4 ms) -> LATCH! */

    ASSERT_TRUE(st.mode == HYDBOT_STATE_FAULT_LATCHED, "Staircase cliff must enter FAULT_LATCHED");
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_CLIFF_DROP) != 0u, "FAULT_CLIFF_DROP must be latched");
    ASSERT_TRUE(st.last_reaction_us == 4000u, "Cliff reaction time must be exact 4.0 ms");
    ASSERT_NEAR(out.applied_v_mps, 0.0f, 1e-5f, "Velocity must drop instantly to 0.0 m/s");
    ASSERT_TRUE(out.active_hill_hold && out.drive_relay_en,
                "Active regenerative hill-hold must keep wheels locked on podium edge");
    ASSERT_TRUE(out.wheel_targets.mode == HYDBOT_4WS_HILL_HOLD_BRAKE,
                "4WS mode must report HILL_HOLD_BRAKE");
    ASSERT_TRUE(out.active_chime_id == 3u, "Alarm chime must sound on cliff latch");

    /* Return to flat floor WITHOUT clear flag -> must STAY latched! */
    s.cliff_mm[HYDBOT_CLIFF_FL] = 152u;
    for (t = 0; t < 15; ++t) {
        hydbot_safety_on_command(&st, &cmd);
        hydbot_safety_tick(&st, &s, &out);
    }
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_CLIFF_DROP) != 0u && out.applied_v_mps == 0.0f,
                "Cliff fault must remain latched until explicit clear command");

    /* Send explicit clear flag after safe floor settled -> recovers cleanly */
    cmd.flags = HYDBOT_CMD_FLAG_CLEAR_LATCH;
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_CLIFF_DROP) == 0u && st.mode == HYDBOT_STATE_OK,
                "Cliff latch must clear after safe floor + explicit clear flag");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 5: 15 cm Unfenced Lateral Curb & Open-Drain Missing Grate Abyss       */
/* -------------------------------------------------------------------------- */
static int test_05_lateral_curb_and_open_drain_cliff(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(550, 0, 1u);

    /* Case A: 15 cm podium curb -> cliff_fl reads 411 mm (> 300 mm) */
    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);
    s.cliff_mm[HYDBOT_CLIFF_FL] = 411u;
    hydbot_safety_tick(&st, &s, &out);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_CLIFF_DROP) != 0u && out.applied_v_mps == 0.0f,
                "15 cm lateral curb (411 mm) must trigger cliff halt in 4 ms");

    /* Case B: Reverse into open storm drain (missing grate, 0xFFFF out-of-range abyss on cliff_rr) */
    hydbot_safety_init(&st);
    cmd = make_cmd(-400, 0, 2u);
    hydbot_safety_on_command(&st, &cmd);
    s = make_nominal_sensors();
    s.cliff_mm[HYDBOT_CLIFF_RR] = 0xFFFFu;
    hydbot_safety_tick(&st, &s, &out);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_CLIFF_DROP) != 0u && out.applied_v_mps == 0.0f,
                "Open drain 0xFFFF out-of-range abyss on rear cliff sensor must halt in 4 ms");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 6: Dead Ultrasonic #0 Isolation & Wing Backup on Frameless Glass      */
/* -------------------------------------------------------------------------- */
static int test_06_dead_ultrasonic_0_isolation(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(900, 0, 1u);
    int t;

    hydbot_safety_init(&st);
    /* Transducer #0 fails stuck at 0 mm (v6 hardware_fault_profiles.dead_ultrasonic) */
    s.ultra_mm[HYDBOT_ULTRA_FRONT_CENTER] = 0u;
    s.ultra_mm[HYDBOT_ULTRA_FRONT_LEFT]   = 2100u;
    s.ultra_mm[HYDBOT_ULTRA_FRONT_RIGHT]  = 2100u;

    for (t = 0; t < 5; ++t) {
        hydbot_safety_on_command(&st, &cmd);
        hydbot_safety_tick(&st, &s, &out);
    }

    ASSERT_TRUE(st.dead_ultra_mask == 0x01u, "Beam #0 must be flagged in dead_ultra_mask (0x01)");
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_ULTRA_SENSOR_DEAD) != 0u,
                "FAULT_ULTRA_SENSOR_DEAD diagnostic flag must be set");
    ASSERT_NEAR(out.applied_v_mps, 0.90f, 1e-4f,
                "Robot must NOT deadlock in open corridor when beam #0 is stuck at 0 mm");

    /* Now frameless glass approaches on wings #1/#2 at 780 mm slant -> 780*cos(30)=676 mm < 720 mm! */
    s.ultra_mm[HYDBOT_ULTRA_FRONT_LEFT]  = 780u;
    s.ultra_mm[HYDBOT_ULTRA_FRONT_RIGHT] = 780u;
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);

    ASSERT_TRUE(st.mode == HYDBOT_STATE_STOP_OBSTACLE && out.applied_v_mps == 0.0f,
                "Even with dead beam #0, adjacent wings #1/#2 must catch frameless glass and hard-stop!");

    /* If ALL 3 forward beams (#0,#1,#2) fail simultaneously -> fail-safe halt! */
    s.ultra_mm[HYDBOT_ULTRA_FRONT_LEFT]  = 0xFFFFu;
    s.ultra_mm[HYDBOT_ULTRA_FRONT_RIGHT] = 0u;
    for (t = 0; t < 4; ++t) {
        hydbot_safety_on_command(&st, &cmd);
        hydbot_safety_tick(&st, &s, &out);
    }
    ASSERT_TRUE((st.dead_ultra_mask & 0x07u) == 0x07u &&
                (st.fault_flags & HYDBOT_FAULT_ULTRA_ARRAY_LOSS) != 0u &&
                out.applied_v_mps == 0.0f,
                "Total loss of all 3 forward ultrasonics must trigger fail-safe halt");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 7: Jetson Heartbeat Watchdog (> 120 ms) Smooth Controlled Halt        */
/* -------------------------------------------------------------------------- */
static int test_07_jetson_watchdog_120ms_smooth_halt(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(1200, 0, 1u);
    int t;
    float v_just_after_timeout = 0.0f;

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_NEAR(out.applied_v_mps, 1.20f, 1e-4f, "Initial speed 1.20 m/s");

    /* Run 59 more ticks (total 120 ms elapsed since rx) -> still valid */
    for (t = 0; t < 59; ++t) {
        hydbot_safety_tick(&st, &s, &out);
    }
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_WATCHDOG_TIMEOUT) == 0u,
                "Watchdog must NOT trip at <= 120 ms");

    /* Tick 61 (122 ms > 120 ms) -> watchdog trips with SMOOTH ramp down (not instant slam!) */
    hydbot_safety_tick(&st, &s, &out);
    v_just_after_timeout = out.applied_v_mps;
    ASSERT_TRUE(st.mode == HYDBOT_STATE_STOP_WATCHDOG, "Watchdog must enter STOP_WATCHDOG at 122 ms");
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_WATCHDOG_TIMEOUT) != 0u, "Watchdog fault flag must be set");
    ASSERT_TRUE(v_just_after_timeout < 1.20f && v_just_after_timeout > 1.15f,
                "Watchdog halt must decelerate smoothly at 1.8 m/s^2 (not instant slam)");

    /* After 400 ticks (800 ms) must reach 0.0 m/s and engage hill-hold */
    for (t = 0; t < 400; ++t) {
        hydbot_safety_tick(&st, &s, &out);
    }
    ASSERT_NEAR(out.applied_v_mps, 0.0f, 1e-5f, "Smooth watchdog halt must reach 0.0 m/s");
    ASSERT_TRUE(out.active_hill_hold, "Hill-hold brake must engage once watchdog halt finishes");

    /* Fresh valid Jetson packet restores operation automatically */
    cmd = make_cmd(500, 0, 2u);
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(st.mode == HYDBOT_STATE_OK && fabsf(out.applied_v_mps - 0.50f) < 1e-4f,
                "Fresh Jetson heartbeat must recover cleanly from watchdog halt");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 8: Physical NC E-Stop Hardware Relay Cutoff & Latch                   */
/* -------------------------------------------------------------------------- */
static int test_08_physical_nc_estop_cutoff(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(1000, 200, 1u);

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(out.drive_relay_en && out.applied_v_mps > 0.9f, "Healthy drive before E-stop");

    /* Press mushroom E-stop (opens NC loop) -> instant 2 ms cutoff */
    s.estop_nc_closed = false;
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(st.mode == HYDBOT_STATE_FAULT_LATCHED, "E-stop must enter FAULT_LATCHED");
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_ESTOP) != 0u, "FAULT_ESTOP must be set");
    ASSERT_TRUE(!out.drive_relay_en, "48V drive contactor MUST open immediately on E-stop");
    ASSERT_NEAR(out.applied_v_mps, 0.0f, 1e-5f, "Velocity must be 0.0 m/s");
    ASSERT_TRUE(st.last_reaction_us == 2000u, "E-stop firmware reaction must be 2.0 ms");

    /* Attempt clear while switch still open -> MUST reject clear! */
    cmd.flags = HYDBOT_CMD_FLAG_CLEAR_LATCH;
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(!out.drive_relay_en && (st.fault_flags & HYDBOT_FAULT_ESTOP) != 0u,
                "E-stop must never clear while physical NC switch is open");

    /* Twist-release mushroom switch + send clear command -> recovers */
    s.estop_nc_closed = true;
    cmd.flags = HYDBOT_CMD_FLAG_CLEAR_LATCH;
    hydbot_safety_on_command(&st, &cmd);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(out.drive_relay_en && (st.fault_flags & HYDBOT_FAULT_ESTOP) == 0u,
                "E-stop must clear once NC switch is closed and reset command sent");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 9: IMU Tip-Over Guard (|pitch| > 26 deg or |roll| > 24 deg)           */
/* -------------------------------------------------------------------------- */
static int test_09_imu_tip_over_guard(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(700, 0, 1u);

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);

    /* 25.0 deg pitch + 23.0 deg roll -> below limits, still safe */
    s.imu_pitch_deg = 25.0f;
    s.imu_roll_deg  = -23.0f;
    hydbot_safety_tick(&st, &s, &out);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_TIP_OVER) == 0u && out.drive_relay_en,
                "25 deg pitch / 23 deg roll must stay within safe limits");

    /* 26.8 deg pitch (> 26 deg) -> trips in 4.0 ms & opens drive contactor */
    s.imu_pitch_deg = 26.8f;
    s.imu_roll_deg  = 0.0f;
    hydbot_safety_tick(&st, &s, &out);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_TIP_OVER) != 0u && !out.drive_relay_en &&
                out.applied_v_mps == 0.0f,
                "|pitch| > 26 deg must latch FAULT_TIP_OVER and cut drive relay");

    /* Fresh state: -24.6 deg roll (> 24 deg) -> trips in 4.0 ms */
    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);
    s = make_nominal_sensors();
    s.imu_roll_deg = -24.6f;
    hydbot_safety_tick(&st, &s, &out);
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_TIP_OVER) != 0u && !out.drive_relay_en,
                "|roll| > 24 deg must latch FAULT_TIP_OVER and cut drive relay");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 10: Motor Thermal Derating (> 68 C -> 60% cap) & Overtemp Halt (>82C) */
/* -------------------------------------------------------------------------- */
static int test_10_motor_thermal_derating_and_halt(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(1000, 500, 1u);

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);

    /* 65 C -> full speed */
    s.motor_temp_c[HYDBOT_WHEEL_RL] = 65.0f;
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_NEAR(out.applied_v_mps, 1.00f, 1e-4f, "65 C must allow full 1.00 m/s");

    /* 72 C (> 68 C) -> caps speed to exact 60% (0.60 m/s) */
    s.motor_temp_c[HYDBOT_WHEEL_RL] = 72.0f;
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(st.mode == HYDBOT_STATE_DERATED && (st.fault_flags & HYDBOT_FAULT_MOTOR_DERATE) != 0u,
                "72 C must activate thermal derating");
    ASSERT_NEAR(out.applied_v_mps, 0.60f, 1e-4f, "72 C must cap 1.00 m/s to exact 0.60 m/s (60%)");
    ASSERT_NEAR(out.applied_omega_radps, 0.30f, 1e-4f, "72 C must scale omega to 60%");

    /* 84 C (> 82 C) -> full safety halt! */
    s.motor_temp_c[HYDBOT_WHEEL_RL] = 84.0f;
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE(st.mode == HYDBOT_STATE_FAULT_LATCHED &&
                (st.fault_flags & HYDBOT_FAULT_MOTOR_OVERTEMP) != 0u &&
                out.applied_v_mps == 0.0f,
                "84 C (> 82 C) must latch FAULT_MOTOR_OVERTEMP and halt");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 11: 15S LiFePO4 Battery Low-Voltage Cutoff (< 43.2 V / 43200 mV)      */
/* -------------------------------------------------------------------------- */
static int test_11_battery_lfp_undervolt_cutoff(void) {
    HydbotSafetyState st;
    HydbotSensorSnapshot s = make_nominal_sensors();
    HydbotActuatorOutput out;
    HydbotCommandPacket cmd = make_cmd(800, 0, 1u);
    int t;

    hydbot_safety_init(&st);
    hydbot_safety_on_command(&st, &cmd);

    /* 46.0 V (< 46.5 V warn, > 43.2 V cutoff): warning only, still returns to charger! */
    s.batt_mv = 46000u;
    hydbot_safety_tick(&st, &s, &out);
    ASSERT_TRUE((st.fault_flags & HYDBOT_FAULT_BATT_LOW_WARN) != 0u &&
                (st.fault_flags & HYDBOT_FAULT_BATT_UNDERVOLT) == 0u &&
                out.drive_relay_en && fabsf(out.applied_v_mps - 0.80f) < 1e-4f,
                "46.0 V must raise low-SOC warning while still allowing return-to-dock");

    /* 42.9 V (< 43.2 V) sustained for 5 ticks (10 ms) -> cutoff & open 48V contactor! */
    s.batt_mv = 42900u;
    for (t = 0; t < 5; ++t) {
        hydbot_safety_on_command(&st, &cmd);
        hydbot_safety_tick(&st, &s, &out);
    }
    ASSERT_TRUE(st.mode == HYDBOT_STATE_FAULT_LATCHED &&
                (st.fault_flags & HYDBOT_FAULT_BATT_UNDERVOLT) != 0u &&
                !out.drive_relay_en && out.applied_v_mps == 0.0f,
                "42.9 V (< 43.2 V) must latch FAULT_BATT_UNDERVOLT and open 48V drive contactor");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Test 12: Zero-Scrub 4WS Inverse Kinematics Matching sim_core/mujoco_env.py */
/* -------------------------------------------------------------------------- */
static int test_12_four_ws_zero_scrub_kinematics(void) {
    Hydbot4wsTargets tgt;
    float cur_steer[HYDBOT_WHEEL_COUNT] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float rad2deg = 57.2957795f;

    /* 12a. Straight forward (0.80 m/s) */
    hydbot_compute_4ws_targets(0.80f, 0.0f, 0.0f, NULL, &tgt);
    ASSERT_TRUE(tgt.mode == HYDBOT_4WS_STRAIGHT, "Straight forward mode");
    ASSERT_NEAR(tgt.steer_rad[0], 0.0f, 1e-4f, "Straight FL steer = 0");
    ASSERT_NEAR(tgt.wheel_omega_radps[0], 0.80f / 0.12f, 1e-3f, "Straight wheel omega = v/r");

    /* 12b. Bidirectional reverse (-0.40 m/s exiting service lift -> ZERO 180-deg steer flip!) */
    hydbot_compute_4ws_targets(-0.40f, 0.0f, 0.0f, NULL, &tgt);
    ASSERT_TRUE(tgt.mode == HYDBOT_4WS_REVERSE, "Bidirectional reverse mode");
    ASSERT_NEAR(tgt.steer_rad[0], 0.0f, 1e-4f, "Reverse FL steer must remain 0.0 rad");
    ASSERT_NEAR(tgt.steer_rad[3], 0.0f, 1e-4f, "Reverse RR steer must remain 0.0 rad");
    ASSERT_NEAR(tgt.wheel_omega_radps[0], -0.40f / 0.12f, 1e-3f, "Hub motors reverse cleanly");

    /* 12c. Pure in-place zero-scrub pivot (omega = +1.0 rad/s): exact +/-47.60 deg! */
    hydbot_compute_4ws_targets(0.0f, 1.0f, 0.0f, NULL, &tgt);
    ASSERT_TRUE(tgt.mode == HYDBOT_4WS_IN_PLACE_PIVOT, "In-place pivot mode");
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_FL] * rad2deg, -47.6026f, 0.05f, "FL pivot = -47.60 deg");
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_FR] * rad2deg, +47.6026f, 0.05f, "FR pivot = +47.60 deg");
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_RL] * rad2deg, +47.6026f, 0.05f, "RL pivot = +47.60 deg");
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_RR] * rad2deg, -47.6026f, 0.05f, "RR pivot = -47.60 deg");
    ASSERT_TRUE(tgt.wheel_omega_radps[HYDBOT_WHEEL_FL] < 0.0f &&
                tgt.wheel_omega_radps[HYDBOT_WHEEL_FR] > 0.0f,
                "Left wheels reverse and right wheels drive forward for +omega CCW pivot");

    /* 12d. Counter-steering 4WS Ackermann turn (v=0.80, omega=0.80 -> ICR=1.0 m) */
    hydbot_compute_4ws_targets(0.80f, 0.80f, 0.0f, NULL, &tgt);
    ASSERT_TRUE(tgt.mode == HYDBOT_4WS_ACKERMANN, "Ackermann 4WS mode");
    /* Inner FL: atan2(0.23, 1.0 - 0.21) = atan2(0.23, 0.79) = +0.2833 rad; RL = -FL */
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_FL], +0.2833f, 0.002f, "Inner FL Ackermann angle");
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_RL], -0.2833f, 0.002f, "Inner RL counter-steer angle");
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_FR], +0.1878f, 0.002f, "Outer FR Ackermann angle");
    ASSERT_NEAR(tgt.steer_rad[HYDBOT_WHEEL_RR], -0.1878f, 0.002f, "Outer RR counter-steer angle");

    /* 12e. Cosine steer-sync gating prevents lateral scrub while slewing from 0 -> 47.6 deg */
    hydbot_compute_4ws_targets(0.0f, 1.0f, 0.0f, cur_steer, &tgt);
    ASSERT_TRUE(fabsf(tgt.wheel_speed_mps[HYDBOT_WHEEL_FL]) < 0.25f,
                "Cosine steer-sync gating must attenuate wheel drive during large steer slew");
    return 1;
}

typedef int (*TestFn)(void);

typedef struct {
    const char *name;
    TestFn      fn;
} TestCase;

int main(void) {
    static const TestCase suite[12] = {
        {"01_protocol_crc_and_corruption",          test_01_protocol_crc_and_corruption},
        {"02_nominal_and_cargo_interlock",          test_02_nominal_and_cargo_interlock},
        {"03_frameless_glass_ultrasonic_stop",      test_03_frameless_glass_ultrasonic_stop},
        {"04_open_staircase_cliff_4ms_halt",        test_04_open_staircase_cliff_4ms_halt},
        {"05_lateral_curb_and_open_drain_cliff",    test_05_lateral_curb_and_open_drain_cliff},
        {"06_dead_ultrasonic_0_isolation",          test_06_dead_ultrasonic_0_isolation},
        {"07_jetson_watchdog_120ms_smooth_halt",    test_07_jetson_watchdog_120ms_smooth_halt},
        {"08_physical_nc_estop_cutoff",             test_08_physical_nc_estop_cutoff},
        {"09_imu_tip_over_guard",                   test_09_imu_tip_over_guard},
        {"10_motor_thermal_derating_and_halt",      test_10_motor_thermal_derating_and_halt},
        {"11_battery_lfp_undervolt_cutoff",         test_11_battery_lfp_undervolt_cutoff},
        {"12_four_ws_zero_scrub_kinematics",        test_12_four_ws_zero_scrub_kinematics}
    };
    size_t i;

    printf("=== HydBot-4W STM32 Safety Shield C99 Unit Test Suite ===\n");
    for (i = 0u; i < 12u; ++i) {
        int ok;
        g_tests_run++;
        ok = suite[i].fn();
        if (ok) {
            g_tests_passed++;
            printf("  [PASS] %s\n", suite[i].name);
        } else {
            printf("  [FAIL] %s\n", suite[i].name);
        }
    }
    printf("SUMMARY: %d/%d PASSED\n", g_tests_passed, g_tests_run);
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}

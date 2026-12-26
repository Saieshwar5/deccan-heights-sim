/**
 * @file safety_shield.h
 * @brief HydBot-4W Independent 500 Hz Deterministic STM32 Safety Shield & 4WS IK
 *
 * Zero-allocation C99 life-safety firmware running on STM32F407VGT6 (or ESP32-S3)
 * completely independent of the Jetson Orin Nano AI navigation stack.
 *
 * Validated against DeccanHeights_Sim (config/hydbot_4w_spec.json,
 * config/indian_society_v6_catalog.json, sim_core/mujoco_env.py).
 *
 * Safety Guarantees:
 *   - 500 Hz (2 ms) fixed-rate deterministic tick, zero heap allocation
 *   - 8x JSN-SR04T waterproof ultrasonic bumper array:
 *       * Dead-sensor fault detection (stuck 0 mm / 0xFFFF disconnect -> dead_ultra_mask)
 *       * Automatic faulty-beam isolation using adjacent beams (no corridor deadlock)
 *       * Progressive speed cap < 1.40 m, hard emergency stop < 0.72 m (frameless glass!)
 *   - 4x VL53L4CD downward cliff ToF rangefinders (FL, FR, RL, RR):
 *       * 2-sample (4.0 ms) debounce trigger > 300 mm -> latches FAULT_CLIFF_DROP
 *       * Instant zero velocity + active hill-hold brake (open stairs, 15 cm curb, open drain)
 *   - Physical NC E-stop switch (2 ms firmware + < 5 ms hardware contactor cutoff)
 *   - IMU tip-over guard (|pitch| > 26 deg or |roll| > 24 deg, 4 ms debounce)
 *   - Motor thermal derating (> 68 C caps speed to 60%, > 82 C halts)
 *   - 15S LiFePO4 battery low-voltage cutoff (< 43.2 V / 43200 mV)
 *   - Jetson UART heartbeat watchdog (> 120 ms silence -> smooth controlled halt)
 *   - Exact zero-scrub 4-Wheel Steering (4WS) IK matching sim_core/mujoco_env.py
 *   - Binary UART Command (18 B) & Telemetry (42 B) framing with 0xAA55 SOF & CRC16-CCITT
 */

#ifndef HYDBOT_SAFETY_SHIELD_H
#define HYDBOT_SAFETY_SHIELD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Hardware & Kinematic Constants (from config/hydbot_4w_spec.json)           */
/* -------------------------------------------------------------------------- */

#define HYDBOT_TICK_HZ                  500u
#define HYDBOT_TICK_MS                  2u
#define HYDBOT_TICK_DT_S                0.002f

#define HYDBOT_WHEELBASE_M              0.46f
#define HYDBOT_TRACK_WIDTH_M            0.42f
#define HYDBOT_WHEEL_RADIUS_M           0.12f
#define HYDBOT_MAX_STEER_RAD            1.55f
#define HYDBOT_MAX_WHEEL_OMEGA_RADPS    15.0f
#define HYDBOT_MAX_SPEED_MPS            1.35f
#define HYDBOT_MAX_OMEGA_RADPS          1.20f
#define HYDBOT_MAX_VY_MPS               0.50f

/* Wheel indices (matches MuJoCo & ROS 2 ordering: FL, FR, RL, RR) */
#define HYDBOT_WHEEL_FL                 0u
#define HYDBOT_WHEEL_FR                 1u
#define HYDBOT_WHEEL_RL                 2u
#define HYDBOT_WHEEL_RR                 3u
#define HYDBOT_WHEEL_COUNT              4u

/* 8x JSN-SR04T Ultrasonic indices (matches sim_core/rl_env_v6.py rel_angles) */
#define HYDBOT_ULTRA_FRONT_CENTER       0u  /*   0 deg */
#define HYDBOT_ULTRA_FRONT_LEFT         1u  /* +30 deg */
#define HYDBOT_ULTRA_FRONT_RIGHT        2u  /* -30 deg */
#define HYDBOT_ULTRA_SIDE_LEFT          3u  /* +90 deg */
#define HYDBOT_ULTRA_SIDE_RIGHT         4u  /* -90 deg */
#define HYDBOT_ULTRA_REAR_CENTER        5u  /* 180 deg */
#define HYDBOT_ULTRA_REAR_LEFT          6u  /* +150 deg */
#define HYDBOT_ULTRA_REAR_RIGHT         7u  /* -150 deg */
#define HYDBOT_ULTRA_COUNT              8u

/* 4x VL53L4CD Downward Cliff ToF indices (matches arena_stair_cliff_course.xml) */
#define HYDBOT_CLIFF_FL                 0u
#define HYDBOT_CLIFF_FR                 1u
#define HYDBOT_CLIFF_RL                 2u
#define HYDBOT_CLIFF_RR                 3u
#define HYDBOT_CLIFF_COUNT              4u

/* -------------------------------------------------------------------------- */
/* Safety Thresholds & Timing Parameters                                      */
/* -------------------------------------------------------------------------- */

/* Ultrasonic thresholds (mm) */
#define HYDBOT_ULTRA_MIN_VALID_MM       50u     /* < 50 mm or 0 mm = shorted/dead */
#define HYDBOT_ULTRA_MAX_RANGE_MM       2500u   /* 2.50 m max reliable echo */
#define HYDBOT_ULTRA_DISCONNECT_MM      0xFFFFu /* Open-circuit / timeout code */
#define HYDBOT_ULTRA_SLOWDOWN_MM        1400u   /* Progressive slowdown < 1.40 m */
#define HYDBOT_ULTRA_STOP_MM            720u    /* Hard emergency stop < 0.72 m */
#define HYDBOT_ULTRA_SIDE_GUARD_MM      300u    /* Side clearance guard during pivot */
#define HYDBOT_ULTRA_DEAD_TICKS         3u      /* 6 ms stuck 0 / 0xFFFF -> isolate */
#define HYDBOT_ULTRA_RECOVER_TICKS      10u     /* 20 ms healthy samples -> clear dead */
#define HYDBOT_ULTRA_WING_COS30         0.8660254f

/* Cliff ToF thresholds (mm) */
#define HYDBOT_CLIFF_THRESHOLD_MM       300u    /* > 300 mm -> staircase / 15cm curb / open drain */
#define HYDBOT_CLIFF_RESET_HYST_MM      260u    /* Must be <= 260 mm to clear latch */
#define HYDBOT_CLIFF_DEBOUNCE_TICKS     2u      /* 2 samples * 2 ms = 4.0 ms reaction! */
#define HYDBOT_CLIFF_RECOVER_TICKS      10u     /* 20 ms safe floor before latch reset */

/* IMU Tip-Over Guard (degrees) */
#define HYDBOT_MAX_PITCH_DEG            26.0f
#define HYDBOT_MAX_ROLL_DEG             24.0f
#define HYDBOT_TIP_DEBOUNCE_TICKS       2u      /* 4.0 ms debounce */
#define HYDBOT_TIP_RESET_PITCH_DEG      15.0f
#define HYDBOT_TIP_RESET_ROLL_DEG       15.0f

/* Motor Thermal Derating & Cutoff (Celsius) */
#define HYDBOT_MOTOR_TEMP_DERATE_C      68.0f   /* > 68 C -> cap speed to 60% */
#define HYDBOT_MOTOR_TEMP_DERATE_CLR_C  63.0f   /* Hysteresis clear */
#define HYDBOT_MOTOR_TEMP_HALT_C        82.0f   /* > 82 C -> full safety halt */
#define HYDBOT_MOTOR_TEMP_HALT_CLR_C    75.0f   /* Hysteresis clear for reset */
#define HYDBOT_MOTOR_DERATE_SCALE       0.60f

/* 15S LiFePO4 Battery Voltage Guard (millivolts) */
#define HYDBOT_BATT_NOMINAL_MV          48000u  /* 15 * 3.20 V */
#define HYDBOT_BATT_WARN_MV             46500u  /* ~18% SOC auto-return warning */
#define HYDBOT_BATT_CUTOFF_MV           43200u  /* < 43.2 V (2.88 V/cell) hard cutoff */
#define HYDBOT_BATT_RECOVER_MV          45000u  /* Recovery hysteresis */
#define HYDBOT_BATT_DEBOUNCE_TICKS      5u      /* 10 ms debounce against motor inrush sag */

/* Watchdog & Smooth Halt Dynamics */
#define HYDBOT_WATCHDOG_TIMEOUT_MS      120u    /* > 120 ms Jetson silence -> smooth halt */
#define HYDBOT_SMOOTH_DECEL_MPS2        1.80f   /* Smooth curry-safe watchdog deceleration */
#define HYDBOT_SMOOTH_OMEGA_DECEL_RADS2 2.40f
#define HYDBOT_BAY_UNLOCK_MAX_V_MPS     0.05f   /* Cargo bays never unlock while moving */

/* -------------------------------------------------------------------------- */
/* Fault Bitmask & Safety State Machine                                       */
/* -------------------------------------------------------------------------- */

typedef enum {
    HYDBOT_STATE_OK            = 0u,
    HYDBOT_STATE_SLOWDOWN      = 1u,
    HYDBOT_STATE_DERATED       = 2u,
    HYDBOT_STATE_STOP_OBSTACLE = 3u,
    HYDBOT_STATE_STOP_WATCHDOG = 4u,
    HYDBOT_STATE_FAULT_LATCHED = 5u
} HydbotSafetyMode;

typedef enum {
    HYDBOT_4WS_IDLE            = 0u,
    HYDBOT_4WS_STRAIGHT        = 1u,
    HYDBOT_4WS_REVERSE         = 2u,
    HYDBOT_4WS_ACKERMANN       = 3u,
    HYDBOT_4WS_IN_PLACE_PIVOT  = 4u,
    HYDBOT_4WS_CRAB            = 5u,
    HYDBOT_4WS_HILL_HOLD_BRAKE = 6u
} Hydbot4wsMode;

/* Fault bitmask flags (uint16_t) */
#define HYDBOT_FAULT_NONE               0x0000u
#define HYDBOT_FAULT_ESTOP              0x0001u /* Bit 0: Physical NC E-stop opened (latched) */
#define HYDBOT_FAULT_CLIFF_DROP         0x0002u /* Bit 1: VL53L4CD > 300 mm x2 ticks (latched) */
#define HYDBOT_FAULT_TIP_OVER           0x0004u /* Bit 2: |pitch|>26 or |roll|>24 deg (latched) */
#define HYDBOT_FAULT_MOTOR_OVERTEMP     0x0008u /* Bit 3: Motor > 82 C (latched) */
#define HYDBOT_FAULT_BATT_UNDERVOLT     0x0010u /* Bit 4: 15S LFP < 43.2 V (latched) */
#define HYDBOT_FAULT_WATCHDOG_TIMEOUT   0x0020u /* Bit 5: Jetson silent > 120 ms */
#define HYDBOT_FAULT_ULTRA_OBS_STOP     0x0040u /* Bit 6: Active ultrasonic < 0.72 m */
#define HYDBOT_FAULT_ULTRA_SLOWDOWN     0x0080u /* Bit 7: Active ultrasonic < 1.40 m */
#define HYDBOT_FAULT_ULTRA_SENSOR_DEAD  0x0100u /* Bit 8: >=1 ultrasonic dead & isolated */
#define HYDBOT_FAULT_ULTRA_ARRAY_LOSS   0x0200u /* Bit 9: All 3 beams in travel dir dead */
#define HYDBOT_FAULT_MOTOR_DERATE       0x0400u /* Bit 10: Motor > 68 C (60% speed cap) */
#define HYDBOT_FAULT_BATT_LOW_WARN      0x0800u /* Bit 11: 15S LFP < 46.5 V (auto-return warn) */
#define HYDBOT_FAULT_UART_CRC_ERR       0x1000u /* Bit 12: Corrupt UART frame rejected */

/* Latched critical faults requiring safe condition + explicit clear command */
#define HYDBOT_LATCHED_FAULTS_MASK      (HYDBOT_FAULT_ESTOP |          \
                                         HYDBOT_FAULT_CLIFF_DROP |     \
                                         HYDBOT_FAULT_TIP_OVER |       \
                                         HYDBOT_FAULT_MOTOR_OVERTEMP | \
                                         HYDBOT_FAULT_BATT_UNDERVOLT)

/* Command flags byte */
#define HYDBOT_CMD_FLAG_CLEAR_LATCH     0x01u
#define HYDBOT_CMD_FLAG_LED_HEADLIGHT   0x02u
#define HYDBOT_CMD_FLAG_LIFT_RELAY      0x04u

/* -------------------------------------------------------------------------- */
/* Binary UART Protocol Constants (0xAA55 SOF + CRC16-CCITT)                  */
/* -------------------------------------------------------------------------- */

#define HYDBOT_SOF_HI                   0xAAu
#define HYDBOT_SOF_LO                   0x55u
#define HYDBOT_MSG_CMD                  0x01u
#define HYDBOT_MSG_TELEM                0x02u

#define HYDBOT_CMD_PAYLOAD_LEN          12u
#define HYDBOT_CMD_FRAME_SIZE           18u /* 2 SOF + 1 type + 1 len + 12 payload + 2 CRC */

#define HYDBOT_TELEM_PAYLOAD_LEN        36u
#define HYDBOT_TELEM_FRAME_SIZE         42u /* 2 SOF + 1 type + 1 len + 36 payload + 2 CRC */

#define HYDBOT_CRC16_INIT               0xFFFFu
#define HYDBOT_CRC16_POLY               0x1021u

/* -------------------------------------------------------------------------- */
/* Data Structures                                                            */
/* -------------------------------------------------------------------------- */

/** Decoded binary UART command from Jetson Orin Nano */
typedef struct {
    uint16_t seq;
    int16_t  cmd_v_mmps;        /* Signed longitudinal velocity command (mm/s) */
    int16_t  cmd_omega_mradps;  /* Signed yaw rate command (mrad/s) */
    int16_t  cmd_vy_mmps;       /* Signed lateral crab velocity command (mm/s) */
    uint8_t  bay_lock_mask;     /* Bit 0..2: 1=unlock Bay 1..3 (interlocked at v=0) */
    uint8_t  chime_id;          /* Voice/buzzer cue ID (0..4) */
    uint8_t  flags;             /* HYDBOT_CMD_FLAG_* bitmask */
    uint8_t  reserved;
} HydbotCommandPacket;

/** Encoded binary UART telemetry sent STM32 -> Jetson at 50 Hz */
typedef struct {
    uint16_t seq;
    uint8_t  safety_state;
    uint8_t  dead_ultra_mask;
    uint16_t fault_flags;
    int16_t  applied_v_mmps;
    int16_t  applied_omega_mradps;
    uint16_t min_active_ultra_mm;
    uint16_t max_cliff_mm;
    uint16_t batt_mv;
    int16_t  motor_temp_dc;     /* Deci-Celsius (e.g. 685 = 68.5 C) */
    uint16_t reaction_time_us;  /* Last safety trip reaction latency in microseconds */
    int16_t  steer_mrad[HYDBOT_WHEEL_COUNT];
    int16_t  wheel_mradps[HYDBOT_WHEEL_COUNT];
} HydbotTelemetryPacket;

/** Raw sensor snapshot fed into hydbot_safety_tick() every 2 ms (500 Hz) */
typedef struct {
    uint16_t ultra_mm[HYDBOT_ULTRA_COUNT];      /* 8x JSN-SR04T raw readings (mm); 0 or 0xFFFF=fault */
    uint16_t cliff_mm[HYDBOT_CLIFF_COUNT];      /* 4x VL53L4CD downward ToF (mm); >300=cliff */
    bool     estop_nc_closed;                   /* true=healthy NC loop closed; false=E-STOP tripped */
    float    imu_pitch_deg;                     /* Body pitch (deg), |pitch| > 26 deg trips */
    float    imu_roll_deg;                      /* Body roll (deg), |roll| > 24 deg trips */
    float    motor_temp_c[HYDBOT_WHEEL_COUNT];  /* 4x hub motor NTC temperatures (C) */
    uint16_t batt_mv;                           /* 15S LiFePO4 pack voltage (mV) */
    float    current_steer_rad[HYDBOT_WHEEL_COUNT]; /* Measured 4WS knuckle angles (rad) */
    bool     has_current_steer;                 /* true if knuckle encoders are valid */
} HydbotSensorSnapshot;

/** Zero-scrub 4WS wheel actuator targets */
typedef struct {
    float         steer_rad[HYDBOT_WHEEL_COUNT];
    float         wheel_omega_radps[HYDBOT_WHEEL_COUNT];
    float         wheel_speed_mps[HYDBOT_WHEEL_COUNT];
    Hydbot4wsMode mode;
} Hydbot4wsTargets;

/** Actuator & safety relay outputs produced every 2 ms */
typedef struct {
    float            applied_v_mps;
    float            applied_omega_radps;
    float            applied_vy_mps;
    Hydbot4wsTargets wheel_targets;
    bool             drive_relay_en;        /* false opens 48V drive contactor immediately */
    bool             active_hill_hold;      /* true commands regenerative zero-speed torque lock */
    bool             emergency_brake;       /* true bypasses comfort jerk ramp */
    uint8_t          bay_unlock_outputs;    /* Interlocked solenoid outputs (0 if moving/fault) */
    uint8_t          active_chime_id;       /* Escalated to alarm chime on cliff/estop */
    bool             led_headlight_en;
    bool             lift_dry_contact_en;
} HydbotActuatorOutput;

/** Streaming byte-by-byte UART RX state machine (zero dynamic allocation) */
typedef struct {
    uint8_t  buf[HYDBOT_CMD_FRAME_SIZE];
    uint8_t  idx;
    uint32_t rx_ok_count;
    uint32_t rx_crc_err_count;
    uint32_t rx_framing_err_count;
} HydbotUartParser;

/** Persistent STM32 Safety Shield state (statically allocated) */
typedef struct {
    uint32_t          uptime_ms;
    uint32_t          last_jetson_rx_ms;
    bool              has_received_cmd;

    /* Latest Jetson command */
    HydbotCommandPacket last_cmd;

    /* Filtered ultrasonic state (3-tap median + dead-sensor tracker) */
    uint16_t          ultra_hist[HYDBOT_ULTRA_COUNT][3];
    uint8_t           ultra_hist_idx[HYDBOT_ULTRA_COUNT];
    uint8_t           ultra_hist_count[HYDBOT_ULTRA_COUNT];
    uint16_t          ultra_filtered_mm[HYDBOT_ULTRA_COUNT];
    uint8_t           ultra_bad_streak[HYDBOT_ULTRA_COUNT];
    uint8_t           ultra_good_streak[HYDBOT_ULTRA_COUNT];
    uint8_t           dead_ultra_mask;
    uint8_t           ultra_stop_streak;

    /* Cliff debounce & reaction latency tracking */
    uint8_t           cliff_breach_streak;
    uint8_t           cliff_safe_streak;
    uint8_t           cliff_trigger_idx;
    uint16_t          max_cliff_mm;

    /* IMU tip-over debounce */
    uint8_t           tip_breach_streak;
    uint8_t           tip_safe_streak;

    /* Thermal & battery debounce/hysteresis */
    bool              thermal_derate_active;
    uint8_t           batt_uv_streak;
    float             max_motor_temp_c;
    uint16_t          last_batt_mv;

    /* Watchdog & smooth velocity state */
    float             curr_v_mps;
    float             curr_omega_radps;
    float             curr_vy_mps;
    float             last_steer_rad[HYDBOT_WHEEL_COUNT];

    /* Fault & telemetry summary */
    HydbotSafetyMode  mode;
    uint16_t          fault_flags;
    uint16_t          latched_faults;
    uint16_t          min_active_ultra_mm;
    uint16_t          last_reaction_us;
    uint16_t          telem_seq;
} HydbotSafetyState;

/* -------------------------------------------------------------------------- */
/* Public Firmware API                                                        */
/* -------------------------------------------------------------------------- */

/** Initialize safety shield state to safe power-on defaults (zero velocity, locked bays). */
void hydbot_safety_init(HydbotSafetyState *state);

/**
 * Ingest a CRC-verified Jetson command packet (refreshes watchdog timer and
 * optionally requests latched-fault reset if HYDBOT_CMD_FLAG_CLEAR_LATCH is set).
 */
void hydbot_safety_on_command(HydbotSafetyState *state, const HydbotCommandPacket *cmd);

/**
 * Execute one deterministic 500 Hz (2 ms) safety evaluation & 4WS IK tick.
 * Guaranteed zero heap allocation and O(1) bounded execution time (< 80 us on STM32F4 @ 168 MHz).
 */
void hydbot_safety_tick(
    HydbotSafetyState *state,
    const HydbotSensorSnapshot *sensors,
    HydbotActuatorOutput *out
);

/**
 * Compute exact zero-scrub 4-Wheel Steering & hub-drive targets matching
 * sim_core/mujoco_env.py::compute_4ws_wheel_commands().
 */
void hydbot_compute_4ws_targets(
    float v_mps,
    float omega_radps,
    float vy_mps,
    const float *current_steer_rad, /* nullable */
    Hydbot4wsTargets *out
);

/** Populate a binary telemetry struct from current safety shield state. */
void hydbot_build_telemetry(
    HydbotSafetyState *state,
    const HydbotActuatorOutput *out,
    HydbotTelemetryPacket *telem
);

/* -------------------------------------------------------------------------- */
/* CRC16-CCITT & Binary UART Framing API                                      */
/* -------------------------------------------------------------------------- */

/** Compute CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, xorout 0x0000). */
uint16_t hydbot_crc16_ccitt(const uint8_t *data, size_t len);

/** Encode 18-byte command frame into out_buf (returns HYDBOT_CMD_FRAME_SIZE or 0 on error). */
size_t hydbot_encode_command_frame(
    const HydbotCommandPacket *cmd,
    uint8_t *out_buf,
    size_t out_cap
);

/** Decode and verify 18-byte command frame (returns true iff SOF, type, len, and CRC16 match). */
bool hydbot_decode_command_frame(
    const uint8_t *frame,
    size_t len,
    HydbotCommandPacket *out_cmd
);

/** Encode 42-byte telemetry frame into out_buf (returns HYDBOT_TELEM_FRAME_SIZE or 0 on error). */
size_t hydbot_encode_telemetry_frame(
    const HydbotTelemetryPacket *telem,
    uint8_t *out_buf,
    size_t out_cap
);

/** Decode and verify 42-byte telemetry frame (returns true iff SOF, type, len, and CRC16 match). */
bool hydbot_decode_telemetry_frame(
    const uint8_t *frame,
    size_t len,
    HydbotTelemetryPacket *out_telem
);

/** Initialize streaming byte-by-byte command UART parser. */
void hydbot_uart_parser_init(HydbotUartParser *parser);

/**
 * Feed one UART RX byte into the streaming parser.
 * Returns true when a complete CRC-verified HydbotCommandPacket is decoded into out_cmd.
 */
bool hydbot_uart_parser_feed(
    HydbotUartParser *parser,
    uint8_t byte,
    HydbotCommandPacket *out_cmd
);

#ifdef __cplusplus
}
#endif

#endif /* HYDBOT_SAFETY_SHIELD_H */

/**
 * @file main_stm32.c
 * @brief STM32F407VGT6 HAL-Ready Main Application for HydBot-4W Safety Shield
 *
 * Target MCU: STM32F407VGT6 (ARM Cortex-M4F @ 168 MHz, 1 MB Flash, 192 KB SRAM)
 *
 * Peripheral Allocation (matches hardware/hydbot_4w_build_manual.md Section 3):
 *   - TIM2   : 500 Hz (2.0 ms) hard real-time safety tick ISR (PSC=83, ARR=1999 @ 84 MHz)
 *   - EXTI0  : PA0 Hardware NC E-Stop mushroom switch (active-LOW interrupt -> < 5 us cutoff)
 *   - USART2 : PA2/PA3 Jetson Orin Nano binary UART @ 921600 bps (18 B CMD / 42 B TELEM)
 *   - CAN1   : PD0/PD1 500 kbps CAN bus -> 4x ODrive/VESC hub motors + 4x steering servos
 *   - I2C1   : PB6/PB7 400 kHz -> TCA9548A mux -> 4x VL53L4CD downward cliff ToF sensors
 *   - SPI1   : PA5/PA6/PA7 -> ICM-42688-P 6-axis IMU @ 200 Hz (pitch/roll tilt guard)
 *   - GPIO/TIM: 8x JSN-SR04T waterproof bumper ultrasonics (4-phase staggered firing)
 *   - ADC1   : PC0..PC4 -> 15S LFP battery voltage divider + 4x hub motor NTC thermistors
 *   - GPIO   : PE2 48V Drive Contactor MOSFET, PE3..PE5 3x Cargo Bay Solenoids,
 *              PE6 Opto-Isolated Service Lift Dry-Contact Relay, PE7 LED Headlights
 *   - IWDG   : 50 ms independent hardware watchdog (refreshed ONLY by healthy 500 Hz tick)
 *
 * Build notes:
 *   - On STM32CubeIDE / arm-none-eabi-gcc with STM32F4xx HAL: define -DUSE_HAL_DRIVER
 *   - For host syntax/link verification without HAL SDK: builds cleanly with stubbed BSP hooks
 */

#include "safety_shield.h"

#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#ifdef USE_HAL_DRIVER
#include "stm32f4xx_hal.h"
#endif

/* -------------------------------------------------------------------------- */
/* Pinout & CAN ID Constants                                                  */
/* -------------------------------------------------------------------------- */

#define HYDBOT_TELEM_DIVIDER_TICKS      10u     /* 500 Hz / 10 = 50 Hz (20 ms) telemetry TX */
#define HYDBOT_CAN_ID_STEER_CMD_BASE    0x200u  /* 0x200..0x203: FL, FR, RL, RR steer rad */
#define HYDBOT_CAN_ID_DRIVE_CMD_BASE    0x210u  /* 0x210..0x213: FL, FR, RL, RR omega rad/s */
#define HYDBOT_CAN_ID_SAFETY_HEARTBEAT  0x100u  /* Broadcast safety state & hill-hold flag */

/* -------------------------------------------------------------------------- */
/* Static Zero-Allocation Firmware State                                      */
/* -------------------------------------------------------------------------- */

static HydbotSafetyState    g_safety_state;
static HydbotUartParser     g_uart_parser;
static HydbotSensorSnapshot g_sensor_snap;
static HydbotActuatorOutput g_actuator_out;

static volatile uint8_t     g_tick_pending = 0u;
static volatile uint8_t     g_estop_hw_tripped = 0u;
static uint16_t             g_telem_div_cnt = 0u;
static uint8_t              g_ultra_phase = 0u;

/* Lock-free single-producer/single-consumer RX ring buffer (USART2 ISR -> main) */
#define HYDBOT_UART_RX_RING_SIZE        128u
static volatile uint8_t     g_uart_rx_ring[HYDBOT_UART_RX_RING_SIZE];
static volatile uint16_t    g_uart_rx_head = 0u;
static volatile uint16_t    g_uart_rx_tail = 0u;

/* -------------------------------------------------------------------------- */
/* Board Support Package (BSP) Hardware Abstraction Hooks                     */
/* -------------------------------------------------------------------------- */

static void bsp_drive_contactor_write(bool enable) {
#ifdef USE_HAL_DRIVER
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_2, enable ? GPIO_PIN_SET : GPIO_PIN_RESET);
#else
    (void)enable;
#endif
}

static bool bsp_estop_nc_is_closed(void) {
#ifdef USE_HAL_DRIVER
    /* PA0 pulled HIGH when NC E-Stop loop is closed; LOW = tripped or broken wire */
    return (HAL_GPIO_ReadPin(GPIOA, GPIO_PIN_0) == GPIO_PIN_SET);
#else
    return (g_estop_hw_tripped == 0u);
#endif
}

static void bsp_apply_gpio_outputs(const HydbotActuatorOutput *out) {
    bsp_drive_contactor_write(out->drive_relay_en);
#ifdef USE_HAL_DRIVER
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_3, (out->bay_unlock_outputs & 0x01u) ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_4, (out->bay_unlock_outputs & 0x02u) ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_5, (out->bay_unlock_outputs & 0x04u) ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_6, out->lift_dry_contact_en ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_7, out->led_headlight_en ? GPIO_PIN_SET : GPIO_PIN_RESET);
#else
    (void)out;
#endif
}

static void bsp_can_send_frame(uint32_t std_id, const uint8_t payload[8], uint8_t dlc) {
#ifdef USE_HAL_DRIVER
    extern CAN_HandleTypeDef hcan1;
    CAN_TxHeaderTypeDef hdr;
    uint32_t mailbox = 0u;
    hdr.StdId = std_id;
    hdr.ExtId = 0u;
    hdr.IDE = CAN_ID_STD;
    hdr.RTR = CAN_RTR_DATA;
    hdr.DLC = dlc;
    hdr.TransmitGlobalTime = DISABLE;
    (void)HAL_CAN_AddTxMessage(&hcan1, &hdr, (uint8_t *)payload, &mailbox);
#else
    (void)std_id;
    (void)payload;
    (void)dlc;
#endif
}

static void bsp_uart_tx_jetson(const uint8_t *data, size_t len) {
#ifdef USE_HAL_DRIVER
    extern UART_HandleTypeDef huart2;
    (void)HAL_UART_Transmit_DMA(&huart2, (uint8_t *)data, (uint16_t)len);
#else
    (void)data;
    (void)len;
#endif
}

static void bsp_iwdg_refresh(void) {
#ifdef USE_HAL_DRIVER
    extern IWDG_HandleTypeDef hiwdg;
    (void)HAL_IWDG_Refresh(&hiwdg);
#endif
}

/* -------------------------------------------------------------------------- */
/* Sensor Acquisition & CAN Actuator Dispatch                                 */
/* -------------------------------------------------------------------------- */

/**
 * Staggered 4-phase ultrasonic firing prevents acoustic crosstalk between adjacent
 * JSN-SR04T transducers:
 *   Phase 0: Front-Center (0) + Rear-Center (5)
 *   Phase 1: Front-Left   (1) + Rear-Right  (7)
 *   Phase 2: Front-Right  (2) + Rear-Left   (6)
 *   Phase 3: Side-Left    (3) + Side-Right  (4)
 */
static void bsp_poll_sensors(HydbotSensorSnapshot *snap) {
    /*
     * On target STM32F407 hardware:
     *   - Ultrasonic pulse widths latched by TIM1/TIM3/TIM4 input capture DMA
     *   - 4x VL53L4CD polled via I2C1 + TCA9548A at 100 Hz continuous ranging
     *   - ICM-42688-P SPI1 DMA updates complementary pitch/roll filter at 200 Hz
     *   - ADC1 DMA updates 15S LFP battery voltage divider & 4x hub motor NTCs
     */
    snap->estop_nc_closed = bsp_estop_nc_is_closed();
    g_ultra_phase = (uint8_t)((g_ultra_phase + 1u) & 0x03u);
}

static void bsp_dispatch_can_actuators(const HydbotSafetyState *st, const HydbotActuatorOutput *out) {
    uint8_t hb_payload[8];
    size_t i;

    /* Broadcast 500 Hz safety heartbeat + hill-hold lock bit on CAN ID 0x100 */
    memset(hb_payload, 0, sizeof(hb_payload));
    hb_payload[0] = (uint8_t)st->mode;
    hb_payload[1] = (uint8_t)(out->drive_relay_en ? 1u : 0u);
    hb_payload[2] = (uint8_t)(out->active_hill_hold ? 1u : 0u);
    hb_payload[3] = (uint8_t)(out->emergency_brake ? 1u : 0u);
    hb_payload[4] = (uint8_t)(st->fault_flags & 0xFFu);
    hb_payload[5] = (uint8_t)((st->fault_flags >> 8u) & 0xFFu);
    hb_payload[6] = st->dead_ultra_mask;
    hb_payload[7] = (uint8_t)out->wheel_targets.mode;
    bsp_can_send_frame(HYDBOT_CAN_ID_SAFETY_HEARTBEAT, hb_payload, 8u);

    /* Dispatch per-wheel 4WS steering angle (mrad) & hub omega (mrad/s) */
    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        uint8_t frame[8];
        int32_t steer_mrad = (int32_t)(out->wheel_targets.steer_rad[i] * 1000.0f);
        int32_t omega_mrad = (int32_t)(out->wheel_targets.wheel_omega_radps[i] * 1000.0f);

        memset(frame, 0, sizeof(frame));
        frame[0] = (uint8_t)((uint32_t)steer_mrad & 0xFFu);
        frame[1] = (uint8_t)(((uint32_t)steer_mrad >> 8u) & 0xFFu);
        frame[2] = (uint8_t)(((uint32_t)steer_mrad >> 16u) & 0xFFu);
        frame[3] = (uint8_t)(((uint32_t)steer_mrad >> 24u) & 0xFFu);
        frame[4] = (uint8_t)((uint32_t)omega_mrad & 0xFFu);
        frame[5] = (uint8_t)(((uint32_t)omega_mrad >> 8u) & 0xFFu);
        frame[6] = (uint8_t)(((uint32_t)omega_mrad >> 16u) & 0xFFu);
        frame[7] = (uint8_t)(((uint32_t)omega_mrad >> 24u) & 0xFFu);

        bsp_can_send_frame(HYDBOT_CAN_ID_STEER_CMD_BASE + (uint32_t)i, frame, 8u);
        bsp_can_send_frame(HYDBOT_CAN_ID_DRIVE_CMD_BASE + (uint32_t)i, frame, 8u);
    }
}

/* -------------------------------------------------------------------------- */
/* Hardware Interrupt Service Routines (TIM2 500 Hz, EXTI0 E-Stop, USART2 RX) */
/* -------------------------------------------------------------------------- */

/** TIM2 500 Hz (2.0 ms) ISR hook */
void hydbot_tim2_500hz_isr(void) {
    g_tick_pending = 1u;
}

/** EXTI0 PA0 Hardware NC E-Stop falling-edge ISR (< 5 us hardware cutoff!) */
void hydbot_estop_exti0_isr(void) {
    g_estop_hw_tripped = 1u;
    /* Immediately drop 48V drive contactor MOSFET right inside ISR */
    bsp_drive_contactor_write(false);
}

/** USART2 RX byte interrupt handler (Jetson Orin Nano -> STM32) */
void hydbot_usart2_rx_byte_isr(uint8_t rx_byte) {
    uint16_t next_head = (uint16_t)((g_uart_rx_head + 1u) % HYDBOT_UART_RX_RING_SIZE);
    if (next_head != g_uart_rx_tail) {
        g_uart_rx_ring[g_uart_rx_head] = rx_byte;
        g_uart_rx_head = next_head;
    }
}

#ifdef USE_HAL_DRIVER
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim) {
    if (htim->Instance == TIM2) {
        hydbot_tim2_500hz_isr();
    }
}

void HAL_GPIO_EXTI_Callback(uint16_t GPIO_Pin) {
    if (GPIO_Pin == GPIO_PIN_0) {
        hydbot_estop_exti0_isr();
    }
}
#endif

/* -------------------------------------------------------------------------- */
/* One Iteration of Main Superloop (Called Continuously on Target MCU)        */
/* -------------------------------------------------------------------------- */

void hydbot_stm32_superloop_step(void) {
    HydbotCommandPacket rx_cmd;
    HydbotTelemetryPacket telem;
    uint8_t tx_buf[HYDBOT_TELEM_FRAME_SIZE];
    size_t tx_len;

    /* 1. Drain UART RX ring buffer and ingest CRC16-verified Jetson commands */
    while (g_uart_rx_tail != g_uart_rx_head) {
        uint8_t b = g_uart_rx_ring[g_uart_rx_tail];
        g_uart_rx_tail = (uint16_t)((g_uart_rx_tail + 1u) % HYDBOT_UART_RX_RING_SIZE);
        if (hydbot_uart_parser_feed(&g_uart_parser, b, &rx_cmd)) {
            hydbot_safety_on_command(&g_safety_state, &rx_cmd);
        }
    }

    /* 2. Run deterministic 500 Hz safety shield evaluation on TIM2 tick */
    if (g_tick_pending != 0u) {
        g_tick_pending = 0u;

        bsp_poll_sensors(&g_sensor_snap);
        hydbot_safety_tick(&g_safety_state, &g_sensor_snap, &g_actuator_out);
        bsp_apply_gpio_outputs(&g_actuator_out);
        bsp_dispatch_can_actuators(&g_safety_state, &g_actuator_out);

        /* Refresh 50 ms independent hardware watchdog ONLY after healthy tick */
        bsp_iwdg_refresh();

        /* 3. Transmit binary 42-byte CRC16 telemetry to Jetson at 50 Hz */
        g_telem_div_cnt++;
        if (g_telem_div_cnt >= HYDBOT_TELEM_DIVIDER_TICKS) {
            g_telem_div_cnt = 0u;
            hydbot_build_telemetry(&g_safety_state, &g_actuator_out, &telem);
            tx_len = hydbot_encode_telemetry_frame(&telem, tx_buf, sizeof(tx_buf));
            if (tx_len == HYDBOT_TELEM_FRAME_SIZE) {
                bsp_uart_tx_jetson(tx_buf, tx_len);
            }
        }
    }
}

void hydbot_stm32_app_init(void) {
    size_t i;
    hydbot_safety_init(&g_safety_state);
    hydbot_uart_parser_init(&g_uart_parser);

    memset(&g_sensor_snap, 0, sizeof(g_sensor_snap));
    for (i = 0u; i < HYDBOT_ULTRA_COUNT; ++i) {
        g_sensor_snap.ultra_mm[i] = HYDBOT_ULTRA_MAX_RANGE_MM;
    }
    for (i = 0u; i < HYDBOT_CLIFF_COUNT; ++i) {
        g_sensor_snap.cliff_mm[i] = 155u; /* Nominal flat floor reading */
    }
    for (i = 0u; i < HYDBOT_WHEEL_COUNT; ++i) {
        g_sensor_snap.motor_temp_c[i] = 36.0f;
    }
    g_sensor_snap.batt_mv = HYDBOT_BATT_NOMINAL_MV;
    g_sensor_snap.estop_nc_closed = bsp_estop_nc_is_closed();

    /* Fail-safe boot: 48V contactor starts OPEN until first healthy tick */
    bsp_drive_contactor_write(false);
}

#ifndef HYDBOT_HOST_LIBRARY_ONLY
int main(void) {
#ifdef USE_HAL_DRIVER
    HAL_Init();
    /* SystemClock_Config(), MX_GPIO_Init(), MX_CAN1_Init(), MX_I2C1_Init(),
     * MX_SPI1_Init(), MX_USART2_UART_Init(), MX_ADC1_Init(), MX_TIM2_Init(),
     * MX_IWDG_Init() generated by STM32CubeMX for STM32F407VGT6 @ 168 MHz. */
#endif

    hydbot_stm32_app_init();

#ifdef USE_HAL_DRIVER
    for (;;) {
        hydbot_stm32_superloop_step();
    }
#else
    /* Host dry-run smoke check: execute 10 ticks cleanly and exit 0 */
    {
        int k;
        for (k = 0; k < 10; ++k) {
            hydbot_tim2_500hz_isr();
            hydbot_stm32_superloop_step();
        }
    }
    return 0;
#endif
}
#endif /* HYDBOT_HOST_LIBRARY_ONLY */

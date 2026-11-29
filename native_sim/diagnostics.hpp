#pragma once
#include <cstdint>

// Separate, opt-in ABI. BattleOptions and BattleResult stay byte-for-byte unchanged.
constexpr int DIAG_RESOURCES = 13; // armor,luck,regen,vamp,spikes,mana,empower,heat,poison,blind,cold,stamina,health
constexpr int DIAG_ITEMS = 128;
constexpr int DIAG_GROUPS = 256;

struct DiagnosticGroup {
    int32_t item_index;
    int32_t target; // 0=self, 1=opponent; from the generic resource profile
    double requirements[DIAG_RESOURCES];
};

struct DiagnosticItem {
    int32_t activations;
    int32_t mini_activations;
    int32_t gem_mini_activations;
    int32_t stamina_failure_ticks;
    int32_t damage_buff_events;
    int32_t invulnerability_start_events;
    int32_t spend_events[DIAG_RESOURCES];
    double first_activation_s;
    double damage;
    double healing;
    double stamina_failure_seconds;
    double produced[DIAG_RESOURCES];
    double consumed[DIAG_RESOURCES];
    double removed[DIAG_RESOURCES];
    double gem_produced[DIAG_RESOURCES];
};

struct DiagnosticResult {
    int32_t abi_version;
    int32_t n_items;
    int32_t n_groups;
    int32_t truncated_items;
    double horizon_s;
    double observed_s;
    double minimum[2][DIAG_RESOURCES];
    double maximum[2][DIAG_RESOURCES];
    double time_integral[2][DIAG_RESOURCES];
    double final_resources[2][DIAG_RESOURCES];
    double shortage_seconds[DIAG_GROUPS][DIAG_RESOURCES];
    double sufficient_seconds[DIAG_GROUPS];
    DiagnosticItem items[DIAG_ITEMS];
};

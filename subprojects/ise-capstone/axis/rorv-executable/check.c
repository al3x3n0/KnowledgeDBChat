#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "axis_encode.h"

/* Keep the generated inline C and separately compiled LLVM definitions distinct. */
#define axis_eval_rorv__l0 axis_c_eval_rorv__l0
#define axis_eval_rorv__l1 axis_c_eval_rorv__l1
#define axis_eval_rorv__l2 axis_c_eval_rorv__l2
#define axis_eval_rorv__l3 axis_c_eval_rorv__l3
#include "axis_sim.h"
#undef axis_eval_rorv__l0
#undef axis_eval_rorv__l1
#undef axis_eval_rorv__l2
#undef axis_eval_rorv__l3

extern uint32_t axis_eval_rorv__l0(uint32_t, uint32_t, uint32_t);
extern uint32_t axis_eval_rorv__l1(uint32_t, uint32_t, uint32_t);
extern uint32_t axis_eval_rorv__l2(uint32_t, uint32_t, uint32_t);
extern uint32_t axis_eval_rorv__l3(uint32_t, uint32_t, uint32_t);

static uint32_t (*const eval_ir[])(uint32_t, uint32_t, uint32_t) = {
    axis_eval_rorv__l0, axis_eval_rorv__l1,
    axis_eval_rorv__l2, axis_eval_rorv__l3,
};

/* The lifter keeps each encoded source beside its per-lane view. */
enum {
    DESTINATION,
    PREDICATE_FIELD,
    PREDICATE_LANE,
    VALUE_FIELD,
    VALUE_LANE,
    COUNT_FIELD,
    COUNT_LANE,
    OPERAND_COUNT,
};

typedef struct {
    uint32_t word;
    unsigned retired;
    size_t accesses;
} Program;

static uint32_t fetch(void *context, uint64_t pc, int *ok) {
    const Program *program = context;
    *ok = pc == 0;
    return program->word;
}

static void retire(void *context, const axis_sim_event *event) {
    Program *program = context;
    assert(event->ok && event->wrote);
    assert(event->word == program->word && event->next_pc == 4);
    ++program->retired;
    program->accesses += event->access_count;
}

static uint32_t expected(uint32_t predicate, uint32_t value, uint32_t count) {
    uint64_t repeated = ((uint64_t)value << 32) | value;
    return (predicate & 1u) ? (uint32_t)(repeated >> (count & 31u)) : 0;
}

static void compare_at(const axis_sim *sim, const axis_lift_operand *operand,
                       uint32_t number, uint32_t expected_value) {
    uint32_t actual = (uint32_t)axis_read_operand64(
        sim->regs, AXIS_SIM_REG_SLOTS, operand, number, &sim->state);
    if (actual != expected_value) {
        fprintf(stderr, "%s expected %08" PRIx32 ", got %08" PRIx32 "\n",
                operand->name, expected_value, actual);
        abort();
    }
}

static void verify_word(const uint32_t encoded_operands[VALUE_LANE], unsigned mask,
                        unsigned count) {
    Program program = {0};
    axis_sim_hooks hooks = {.fetch = fetch, .retire = retire, .ctx = &program};
    axis_state64_entry flags = {.name = "nzcv", .value = 5, .width = 4};
    axis_sim sim;
    axis_sim_init(&sim, &hooks, &flags, 1);
    assert(axis_encode_by_index(0, encoded_operands, &program.word));

    axis_lifted first;
    assert(axis_lift(program.word, &first));
    assert(strcmp(first.entry->scalable_origin, "RORV") == 0);
    assert(first.operands[DESTINATION] == encoded_operands[0]);
    assert(first.operands[PREDICATE_FIELD] == encoded_operands[1]);
    assert(first.operands[VALUE_FIELD] == encoded_operands[2]);
    assert(first.operands[COUNT_FIELD] == encoded_operands[3]);

    axis_lifted lanes[4];
    for (unsigned lane = 0; lane < 4; ++lane) {
        const axis_lift_entry *entry = &AXIS_LIFT_TABLE[lane];
        assert(entry->scalable_lane == lane && entry->operand_count == OPERAND_COUNT);
        assert(axis_lift_entry_operands(program.word, entry, &lanes[lane]));
        const axis_lift_operand *ops = entry->operands;
        assert(strcmp(ops[PREDICATE_LANE].kind, "preg") == 0);
        assert(strcmp(ops[VALUE_LANE].kind, "vreg") == 0);
        assert(axis_operand_slot(&ops[PREDICATE_LANE], lanes[lane].operands[PREDICATE_LANE]) !=
               axis_operand_slot(&ops[VALUE_LANE], lanes[lane].operands[VALUE_LANE]));
        uint32_t data = UINT32_C(0x1023579b) ^ (UINT32_C(0xd1110181) * lane);
        uint32_t amount = UINT32_C(0xa5a5a5a0) | ((count + 7 * lane) & 31u);
        uint32_t predicate = UINT32_C(0xfffffffe) | ((mask >> lane) & 1u);
        assert(axis_write_operand64(sim.regs, AXIS_SIM_REG_SLOTS, &ops[VALUE_LANE],
                                   lanes[lane].operands[VALUE_LANE], data, &sim.state));
        assert(axis_write_operand64(sim.regs, AXIS_SIM_REG_SLOTS, &ops[COUNT_LANE],
                                   lanes[lane].operands[COUNT_LANE], amount, &sim.state));
        assert(axis_write_operand64(sim.regs, AXIS_SIM_REG_SLOTS, &ops[PREDICATE_LANE],
                                   lanes[lane].operands[PREDICATE_LANE], predicate, &sim.state));
    }

    uint64_t expected_regs[AXIS_SIM_REG_SLOTS];
    memcpy(expected_regs, sim.regs, sizeof expected_regs);
    uint32_t outputs[4];
    for (unsigned lane = 0; lane < 4; ++lane) {
        const axis_lifted *a = &lanes[lane];
        const axis_lift_operand *ops = a->entry->operands;
        const size_t n = AXIS_SIM_REG_SLOTS;
        uint32_t predicate = (uint32_t)axis_read_operand64(sim.regs, n, &ops[PREDICATE_LANE], a->operands[PREDICATE_LANE], &sim.state);
        uint32_t value = (uint32_t)axis_read_operand64(sim.regs, n, &ops[VALUE_LANE], a->operands[VALUE_LANE], &sim.state);
        uint32_t count_value = (uint32_t)axis_read_operand64(sim.regs, n, &ops[COUNT_LANE], a->operands[COUNT_LANE], &sim.state);
        outputs[lane] = expected(predicate, value, count_value);
        assert(eval_ir[lane](predicate, value, count_value) == outputs[lane]);
        assert(axis_write_operand64(expected_regs, n, &ops[DESTINATION], a->operands[DESTINATION],
                                   outputs[lane], &sim.state));
    }

    assert(axis_sim_step(&sim) == AXIS_SIM_RUNNING);
    assert(sim.pc == 4 && sim.steps == 1 && program.retired == 1);
    assert(program.accesses == 0 && flags.value == 5);
    for (unsigned lane = 0; lane < 4; ++lane) {
        compare_at(&sim, &lanes[lane].entry->operands[DESTINATION], lanes[lane].operands[DESTINATION],
                   outputs[lane]);
    }
    assert(memcmp(expected_regs, sim.regs, sizeof expected_regs) == 0);
}

int main(void) {
    const uint32_t operands[][4] = {
        {8, 0, 5, 6}, {3, 3, 3, 9}, {0, 0, 5, 0},
        {31, 7, 3, 31}, {7, 7, 7, 7}, {24, 6, 24, 4},
    };
    unsigned cases = 0;
    for (size_t i = 0; i < sizeof operands / sizeof *operands; ++i) {
        for (unsigned mask = 0; mask < 16; ++mask) {
            for (unsigned count = 0; count < 32; ++count) {
                verify_word(operands[i], mask, count);
                ++cases;
            }
        }
    }

    Program illegal = {.word = UINT32_MAX};
    axis_sim_hooks hooks = {.fetch = fetch, .ctx = &illegal};
    axis_sim sim;
    axis_sim_init(&sim, &hooks, NULL, 0);
    assert(axis_sim_step(&sim) == AXIS_SIM_UNDECODED);
    assert(sim.pc == 0 && illegal.retired == 0);
    printf("PASS %u packed words, %u LLVM lane results, one undecodable control\n",
           cases, 4 * cases);
    return 0;
}

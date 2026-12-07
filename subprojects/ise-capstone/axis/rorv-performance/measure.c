#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "axis_pack.h"
#include "axis_encode.h"

extern const axis_sim_pack *axis_sim_pack_sve_rorv_zeroing(void);

enum {
    REGISTER_LIMBS = 2,
    VECTOR_BASE = 32,
    PREDICATE_BASE = 96,
    RAW_COUNTS = 24,
    RIGHT_COUNTS = 25,
    LEFT_COUNTS = 26,
    MAX_OPERATIONS = 128 * 8 * 3,
};

typedef struct {
    uint32_t words[MAX_OPERATIONS];
    size_t length;
} Program;

typedef struct {
    uint32_t salt;
    unsigned mask;
    uint32_t counts[4];
} Input;

static uint32_t fetch(void *context, uint64_t pc, int32_t *ok) {
    const Program *program = context;
    *ok = pc % 4 == 0 && pc / 4 < program->length;
    return *ok ? program->words[pc / 4] : 0;
}

static void append(Program *program, size_t instruction, const uint32_t operands[]) {
    assert(program->length < MAX_OPERATIONS);
    assert(axis_encode_by_index(instruction, operands, &program->words[program->length]));
    ++program->length;
}

static size_t encoder_index(const char *mnemonic) {
    for (size_t i = 0; i < AXIS_ENCODE_TABLE_LEN; ++i) {
        if (strcmp(AXIS_ENCODE_TABLE[i].mnemonic, mnemonic) == 0) {
            return i;
        }
    }
    fprintf(stderr, "Missing encoder for %s\n", mnemonic);
    exit(1);
}

static void set_vector(const axis_sim_pack *sim, void *machine, unsigned slot,
                       const uint32_t lanes[4]) {
    for (unsigned i = 0; i < REGISTER_LIMBS; ++i) {
        uint64_t value = lanes[2 * i] | ((uint64_t)lanes[2 * i + 1] << 32);
        sim->set_reg(machine, slot + i, value);
    }
}

static uint32_t scalar_rotate(uint32_t value, uint32_t count) {
    return (uint32_t)((((uint64_t)value << 32) | value) >> (count & 31u));
}

static void measure(const axis_sim_pack *sim, const char *core, int fused,
                    unsigned streams, unsigned repetitions,
                    unsigned input_number, const Input *input) {
    Program program = {0};
    size_t rorv = encoder_index("RORV");
    size_t lsr = encoder_index("STOCK_LSR");
    size_t lsl = encoder_index("STOCK_LSL");
    size_t orr = encoder_index("STOCK_ORR");
    for (unsigned i = 0; i < repetitions; ++i) {
        for (unsigned stream = 0; stream < streams; ++stream) {
            if (fused) {
                uint32_t operands[] = {stream, 0, stream, RAW_COUNTS};
                append(&program, rorv, operands);
            } else {
                uint32_t low[] = {stream + 8, stream, RIGHT_COUNTS};
                uint32_t high[] = {stream + 16, stream, LEFT_COUNTS};
                uint32_t combined[] = {stream, stream + 8, stream + 16};
                append(&program, lsr, low);
                append(&program, lsl, high);
                append(&program, orr, combined);
            }
        }
    }

    axis_pack_sim_hooks hooks = {.fetch = fetch, .ctx = &program};
    void *machine = sim->create(&hooks);
    assert(machine && sim->select_core(machine, core));
    sim->reset(machine, 0, "sve1", NULL, 0);
    assert(sim->register_slots() >= PREDICATE_BASE + REGISTER_LIMBS);

    uint32_t active[4], right[4], left[4], expected[8][4];
    for (unsigned lane = 0; lane < 4; ++lane) {
        active[lane] = (input->mask >> lane) & 1u;
        right[lane] = input->counts[lane] & 31u;
        left[lane] = (32u - right[lane]) & 31u;
    }
    set_vector(sim, machine, PREDICATE_BASE, active);
    set_vector(sim, machine, VECTOR_BASE + REGISTER_LIMBS * RAW_COUNTS, input->counts);
    set_vector(sim, machine, VECTOR_BASE + REGISTER_LIMBS * RIGHT_COUNTS, right);
    set_vector(sim, machine, VECTOR_BASE + REGISTER_LIMBS * LEFT_COUNTS, left);
    for (unsigned stream = 0; stream < streams; ++stream) {
        for (unsigned lane = 0; lane < 4; ++lane) {
            uint32_t data = input->salt ^ (0x9e3779b9u * (1u + stream * 4 + lane));
            /* Zero once before timing. Stock shifts preserve this invariant. */
            expected[stream][lane] = active[lane] ? data : 0;
        }
        set_vector(sim, machine, VECTOR_BASE + REGISTER_LIMBS * stream, expected[stream]);
    }

    sim->count_cycles(machine, 1);
    sim->run(machine, program.length + 1);
    assert(sim->steps(machine) == program.length);
    assert(sim->cycles(machine) > 0);
    assert(sim->replays(machine) == 0 && sim->traps(machine) == 0);

    for (unsigned stream = 0; stream < streams; ++stream) {
        for (unsigned lane = 0; lane < 4; ++lane) {
            uint32_t ref = expected[stream][lane];
            for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
                ref = scalar_rotate(ref, input->counts[lane]);
            }
            unsigned slot = VECTOR_BASE + REGISTER_LIMBS * stream + lane / 2;
            uint32_t actual = (uint32_t)(sim->reg(machine, slot) >> (32u * (lane % 2)));
            if (actual != ref) {
                fprintf(stderr, "%s/%s input %u stream %u lane %u: %08" PRIx32
                        " != %08" PRIx32 "\n", core, fused ? "rorv" : "stock",
                        input_number, stream, lane, actual, ref);
                exit(1);
            }
        }
    }
    printf("%s,%s,%u,%u,%u,%" PRIu64 ",%" PRIu64 "\n",
           core, fused ? "rorv" : "stock", input_number, streams, repetitions,
           sim->steps(machine), sim->cycles(machine));
    sim->destroy(machine);
}

int main(void) {
    const axis_sim_pack *sim = axis_sim_pack_sve_rorv_zeroing();
    const unsigned sizes[] = {31, 65, 127};
    const unsigned streams[] = {1, 8};
    const Input inputs[] = {
        {0x153759abu, 0xdu, {0, 1, 17, 31}},
        {0xd67122cbu, 0x6u, {32, 63, 65, UINT32_MAX}},
    };
    puts("core,arm,input,streams,repetitions,instructions,cycles");
    for (unsigned latency = 1; latency <= 4; ++latency) {
        for (int pipelined = 0; pipelined <= 1; ++pipelined) {
            char core[32];
            snprintf(core, sizeof core, "rotate_l%u_%s", latency,
                     pipelined ? "pipelined" : "serial");
            for (unsigned input = 0; input < sizeof inputs / sizeof *inputs; ++input) {
                for (unsigned s = 0; s < sizeof streams / sizeof *streams; ++s) {
                    for (unsigned size = 0; size < sizeof sizes / sizeof *sizes; ++size) {
                        for (int fused = 0; fused <= 1; ++fused) {
                            measure(sim, core, fused, streams[s], sizes[size], input, &inputs[input]);
                        }
                    }
                }
            }
        }
    }
    return 0;
}

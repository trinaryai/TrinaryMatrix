// x0 weights, x1 signed inputs, x2 output, x3 rows, x4 columns, w5 sum(x).
// Each validated 128-input group is four planes in two consecutive vectors.
// SDOT uses the nonnegative tags directly. Remove the row bias only once.
.text
.arch_extension dotprod
.p2align 4
.globl _tm_packed
_tm_packed:
    movi    v31.16b, #3
Ltm_packed_row:
    mov     x6, x1
    mov     x7, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
Ltm_packed_group:
    ldp     q16, q17, [x0], #32
    ldp     q24, q25, [x6]
    ldp     q26, q27, [x6, #32]
    ushr    v18.16b, v16.16b, #6
    ushr    v19.16b, v17.16b, #6
    ushr    v20.16b, v16.16b, #4
    ushr    v21.16b, v17.16b, #4
    ldp     q28, q29, [x6, #64]
    ushr    v22.16b, v16.16b, #2
    ushr    v23.16b, v17.16b, #2
    and     v20.16b, v20.16b, v31.16b
    and     v21.16b, v21.16b, v31.16b
    sdot    v0.4s, v18.16b, v24.16b
    sdot    v1.4s, v19.16b, v25.16b
    ldp     q4, q5, [x6, #96]
    and     v22.16b, v22.16b, v31.16b
    and     v23.16b, v23.16b, v31.16b
    and     v16.16b, v16.16b, v31.16b
    and     v17.16b, v17.16b, v31.16b
    sdot    v2.4s, v20.16b, v26.16b
    sdot    v3.4s, v21.16b, v27.16b
    add     x6, x6, #128
    sdot    v0.4s, v22.16b, v28.16b
    sdot    v1.4s, v23.16b, v29.16b
    sdot    v2.4s, v16.16b, v4.16b
    sdot    v3.4s, v17.16b, v5.16b
    subs    x7, x7, #128
    b.ne    Ltm_packed_group
    add     v0.4s, v0.4s, v1.4s
    add     v2.4s, v2.4s, v3.4s
    add     v0.4s, v0.4s, v2.4s
    addv    s0, v0.4s
    fmov    w8, s0
    sub     w8, w8, w5
    str     w8, [x2], #4
    subs    x3, x3, #1
    b.ne    Ltm_packed_row
    ret

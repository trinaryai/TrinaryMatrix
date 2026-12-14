// Apple arm64 leaf routines. x0 tags, x1 activations, x2 results,
// x3 positive row count, x4 positive column count. No stack or saved regs.
.text
.p2align 4
.globl _tm_checked
_tm_checked:
    mov     x5, x0
Ltm_row:
    mov     x6, xzr
    mov     x7, xzr
Ltm_cell:
    ldrb    w8, [x5], #1
    ldr     x9, [x1, x6, lsl #3]
    cmp     w8, #1
    csel    x9, xzr, x9, eq
    csetm   x10, lo
    // For -1 select ~x and carry 1. ADCS checks sum-x directly,
    // including i64::MIN, without an overflowing unary negation.
    eor     x9, x9, x10
    cmp     x10, #1
    adcs    x7, x7, x9
    b.vs    Ltm_error
    add     x6, x6, #1
    cmp     x6, x4
    b.lo    Ltm_cell
    str     x7, [x2], #8
    subs    x3, x3, #1
    b.ne    Ltm_row
    sub     x0, x5, x0
    ret
Ltm_error:
    sub     x0, x5, x0
    sub     x0, x0, #1
    ret

// All activations are signed bytes. Each row has at most 16,777,215
// terms. No signed 32-bit lane or sum can overflow. Subtract one from
// each unsigned byte tag to obtain signed weights -1, 0, +1.
.arch_extension dotprod
.p2align 4
.globl _tm_bytes
_tm_bytes:
    movi    v20.16b, #1
Ltm_bytes_row:
    mov     x5, x1
    mov     x6, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cmp     x6, #64
    b.lo    Ltm_reduce
.p2align 4
Ltm_64:
    ldp     q4, q5, [x0], #32
    ldp     q16, q17, [x5], #32
    ldp     q6, q7, [x0], #32
    ldp     q18, q19, [x5], #32
    sub     v4.16b, v4.16b, v20.16b
    sub     v5.16b, v5.16b, v20.16b
    sub     v6.16b, v6.16b, v20.16b
    sub     v7.16b, v7.16b, v20.16b
    sdot    v0.4s, v4.16b, v16.16b
    sdot    v1.4s, v5.16b, v17.16b
    sdot    v2.4s, v6.16b, v18.16b
    sdot    v3.4s, v7.16b, v19.16b
    sub     x6, x6, #64
    cmp     x6, #64
    b.hs    Ltm_64
Ltm_reduce:
    add     v0.4s, v0.4s, v1.4s
    add     v2.4s, v2.4s, v3.4s
    add     v0.4s, v0.4s, v2.4s
    cmp     x6, #16
    b.lo    Ltm_horizontal
Ltm_16:
    ldr     q4, [x0], #16
    ldr     q5, [x5], #16
    sub     v4.16b, v4.16b, v20.16b
    sdot    v0.4s, v4.16b, v5.16b
    sub     x6, x6, #16
    cmp     x6, #16
    b.hs    Ltm_16
Ltm_horizontal:
    addv    s0, v0.4s
    fmov    w7, s0
    cbz     x6, Ltm_store
Ltm_tail:
    ldrb    w8, [x0], #1
    ldrsb   w9, [x5], #1
    sub     w8, w8, #1
    madd    w7, w8, w9, w7
    subs    x6, x6, #1
    b.ne    Ltm_tail
Ltm_store:
    sxtw    x7, w7
    str     x7, [x2], #8
    subs    x3, x3, #1
    b.ne    Ltm_bytes_row
    ret

// Four rows reuse each loaded activation chunk. With 32*N columns the
// loop has no tail. Dot the original byte tags and subtract the common
// input sum (x5) once per row. Each lane sees one quarter of the row,
// so even the uncorrected lane fits i32. Widen before the horizontal sum.
.p2align 4
.globl _tm_four
_tm_four:
Lfour_rows:
    add     x6, x0, x4
    add     x7, x6, x4
    add     x8, x7, x4
    mov     x9, x1
    mov     x10, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
.p2align 4
Lfour_cols:
    ldp     q24, q25, [x9], #32
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x6], #32
    ldp     q20, q21, [x7], #32
    ldp     q22, q23, [x8], #32
    sdot    v0.4s, v16.16b, v24.16b
    sdot    v1.4s, v17.16b, v25.16b
    sdot    v2.4s, v18.16b, v24.16b
    sdot    v3.4s, v19.16b, v25.16b
    sdot    v4.4s, v20.16b, v24.16b
    sdot    v5.4s, v21.16b, v25.16b
    sdot    v6.4s, v22.16b, v24.16b
    sdot    v7.4s, v23.16b, v25.16b
    subs    x10, x10, #32
    b.ne    Lfour_cols
    add     v0.4s, v0.4s, v1.4s
    add     v2.4s, v2.4s, v3.4s
    add     v4.4s, v4.4s, v5.4s
    add     v6.4s, v6.4s, v7.4s
    saddlv  d0, v0.4s
    saddlv  d2, v2.4s
    saddlv  d4, v4.4s
    saddlv  d6, v6.4s
    fmov    x11, d0
    fmov    x12, d2
    fmov    x13, d4
    fmov    x14, d6
    sub     x11, x11, x5
    sub     x12, x12, x5
    sub     x13, x13, x5
    sub     x14, x14, x5
    stp     x11, x12, [x2], #16
    stp     x13, x14, [x2], #16
    mov     x0, x8
    subs    x3, x3, #4
    b.ne    Lfour_rows
    ret

// 3x3 only. Each absolute input is at most 2^61. No sum can overflow.
.p2align 4
.globl _tm_three
_tm_three:
    ldp     x3, x4, [x1]
    ldr     x5, [x1, #16]
    ldrb    w6, [x0]
    ldrb    w7, [x0, #1]
    ldrb    w8, [x0, #2]
    ldrb    w9, [x0, #3]
    ldrb    w10, [x0, #4]
    ldrb    w11, [x0, #5]
    ldrb    w12, [x0, #6]
    ldrb    w13, [x0, #7]
    ldrb    w14, [x0, #8]
    add     x15, x3, x4
    add     x15, x15, x5
    neg     x15, x15
    madd    x6, x3, x6, x15
    madd    x9, x3, x9, x15
    madd    x12, x3, x12, x15
    madd    x6, x4, x7, x6
    madd    x9, x4, x10, x9
    madd    x12, x4, x13, x12
    madd    x6, x5, x8, x6
    madd    x9, x5, x11, x9
    madd    x12, x5, x14, x12
    stp     x6, x9, [x2]
    str     x12, [x2, #16]
    ret

	.file	"fold_probe.cpp"
	.text
	.p2align 4
	.globl	_Z10InitBufferj
	.type	_Z10InitBufferj, @function
_Z10InitBufferj:
.LFB33:
	.cfi_startproc
	endbr64
	movl	%edi, g_sink(%rip)
	ret
	.cfi_endproc
.LFE33:
	.size	_Z10InitBufferj, .-_Z10InitBufferj
	.p2align 4
	.globl	_Z8baselineRK6Tiling
	.type	_Z8baselineRK6Tiling, @function
_Z8baselineRK6Tiling:
.LFB34:
	.cfi_startproc
	endbr64
	movl	(%rdi), %eax
	movq	%rdi, %rdx
	addl	$7, %eax
	andl	$-8, %eax
	leal	32(,%rax,4), %edi
	call	_Z10InitBufferj
	movl	4(%rdx), %edi
	imull	8(%rdx), %edi
	addl	$7, %edi
	shrl	$3, %edi
	addl	$1, %edi
	sall	$5, %edi
	jmp	_Z10InitBufferj
	.cfi_endproc
.LFE34:
	.size	_Z8baselineRK6Tiling, .-_Z8baselineRK6Tiling
	.p2align 4
	.globl	_Z7variantRK6Tiling
	.type	_Z7variantRK6Tiling, @function
_Z7variantRK6Tiling:
.LFB35:
	.cfi_startproc
	endbr64
	movl	(%rdi), %ecx
	movq	%rdi, %rdx
	movl	$36, %edi
	leal	7(%rcx), %eax
	andl	$-8, %eax
	cmpl	$2147483647, %ecx
	movl	$1, %ecx
	leal	32(,%rax,4), %eax
	cmovne	%eax, %edi
	movl	4(%rdx), %eax
	movl	8(%rdx), %edx
	cmpl	$2147483647, %eax
	cmove	%ecx, %eax
	movl	%eax, %ecx
	imull	%edx, %ecx
	cmpl	$2147483647, %edx
	cmovne	%ecx, %eax
	call	_Z10InitBufferj
	leal	7(%rax), %edi
	shrl	$3, %edi
	addl	$1, %edi
	sall	$5, %edi
	jmp	_Z10InitBufferj
	.cfi_endproc
.LFE35:
	.size	_Z7variantRK6Tiling, .-_Z7variantRK6Tiling
	.section	.rodata.str1.1,"aMS",@progbits,1
.LC1:
	.string	"%u\n"
	.section	.text.startup,"ax",@progbits
	.p2align 4
	.globl	main
	.type	main, @function
main:
.LFB36:
	.cfi_startproc
	endbr64
	subq	$40, %rsp
	.cfi_def_cfa_offset 48
	leaq	.LC1(%rip), %rsi
	movq	%fs:40, %rax
	movq	%rax, 24(%rsp)
	xorl	%eax, %eax
	movq	.LC0(%rip), %rax
	leaq	8(%rsp), %rdi
	movl	$4, 16(%rsp)
	movq	%rax, 8(%rsp)
	call	_Z8baselineRK6Tiling
	leaq	8(%rsp), %rdi
	call	_Z7variantRK6Tiling
	movl	g_sink(%rip), %edx
	xorl	%eax, %eax
	movl	$2, %edi
	call	__printf_chk@PLT
	movq	24(%rsp), %rax
	subq	%fs:40, %rax
	jne	.L14
	xorl	%eax, %eax
	addq	$40, %rsp
	.cfi_remember_state
	.cfi_def_cfa_offset 8
	ret
.L14:
	.cfi_restore_state
	call	__stack_chk_fail@PLT
	.cfi_endproc
.LFE36:
	.size	main, .-main
	.globl	g_sink
	.bss
	.align 4
	.type	g_sink, @object
	.size	g_sink, 4
g_sink:
	.zero	4
	.section	.rodata.cst8,"aM",@progbits,8
	.align 8
.LC0:
	.long	16
	.long	8
	.ident	"GCC: (Ubuntu 15.2.0-16ubuntu1) 15.2.0"
	.section	.note.GNU-stack,"",@progbits
	.section	.note.gnu.property,"a"
	.align 8
	.long	1f - 0f
	.long	4f - 1f
	.long	5
0:
	.string	"GNU"
1:
	.align 8
	.long	0xc0000002
	.long	3f - 2f
2:
	.long	0x3
3:
	.align 8
4:

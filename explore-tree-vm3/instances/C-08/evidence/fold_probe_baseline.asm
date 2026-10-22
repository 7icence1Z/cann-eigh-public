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

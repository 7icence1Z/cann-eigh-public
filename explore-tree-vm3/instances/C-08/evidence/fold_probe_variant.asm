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

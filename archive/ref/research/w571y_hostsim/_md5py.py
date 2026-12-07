import hashlib
K = [
 0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,
 0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
 0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,
 0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
 0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,
 0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
 0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,
 0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391]
S = [7,12,17,22]*4 + [5,9,14,20]*4 + [4,11,16,23]*4 + [6,10,15,21]*4
M = 0xffffffff
def rol(x,c): return ((x<<c)|(x>>(32-c))) & M
def block(a,b,c,d,w):
    A,B,C,D = a,b,c,d
    for i in range(64):
        if i < 16:      f = (B&C)|((~B)&D); g = i
        elif i < 32:    f = (D&B)|((~D)&C); g = (5*i+1)&15
        elif i < 48:    f = B^C^D;          g = (3*i+5)&15
        else:           f = C^(B|(~D));     g = (7*i)&15
        f &= M
        tmp = D; D = C; C = B
        B = (B + rol((A + f + K[i] + w[g]) & M, S[i])) & M
        A = tmp
    return ((a+A)&M,(b+B)&M,(c+C)&M,(d+D)&M)
msg = b"abc"
blk = msg + b"\x80" + b"\x00"*((56-(len(msg)+1))%64) + (len(msg)*8).to_bytes(8,'little')
print("blklen", len(blk))
w = [int.from_bytes(blk[i*4:i*4+4],'little') for i in range(16)]
st = block(0x67452301,0xefcdab89,0x98badcfe,0x10325476,w)
print([hex(x) for x in st])
out = b"".join(x.to_bytes(4,'little') for x in st).hex()
print(out, "expect", hashlib.md5(msg).hexdigest())

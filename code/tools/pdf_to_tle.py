"""
pdf_to_tle.py -- rebuild a fixed-width TLE file from a "print to PDF" of a
CelesTrak page.

Text extracted from a PDF loses the fixed columns of a TLE, so each line is
re-assembled field by field and VALIDATED with the TLE checksum; anything
that does not check out is dropped and reported.

usage:  pdftotext -layout page.pdf page.txt
        python pdf_to_tle.py page.txt oneweb.tle
"""
import re, sys

def ck(l):
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in l[:68]) % 10

def fix1(t):
    # 1 NNNNNC IIIIIIII EPOCH NDOT NDDOT BSTAR EPH ELCK
    if len(t) != 9 or t[0] != "1":
        return None
    nd = t[4].rjust(10)
    ndd = (t[5] if t[5][0] in "+-" else " " + t[5]).rjust(8)
    bs = (t[6] if t[6][0] in "+-" else " " + t[6]).rjust(8)
    ele, chk = t[8][:-1], t[8][-1]
    l = f"1 {t[1]} {t[2]:<8} {t[3]:<14} {nd} {ndd} {bs} {t[7]} {ele:>4}{chk}"
    return l if len(l) == 69 and ck(l) == int(chk) else None

def fix2(t):
    if len(t) == 9 and len(t[7]) == 11:          # revolution number < 10000: extra space
        t = t[:7] + [t[7] + t[8][:-1].rjust(5) + t[8][-1]]
    if len(t) != 8 or t[0] != "2":
        return None
    tail = t[7]                       # n(11) + rev(5) + checksum(1)
    if len(tail) != 17:
        return None
    n, rev, chk = tail[:11], tail[11:16], tail[16]
    l = f"2 {t[1]} {t[2]:>8} {t[3]:>8} {t[4]:>7} {t[5]:>8} {t[6]:>8} {n}{rev}{chk}"
    return l if len(l) == 69 and ck(l) == int(chk) else None

def main(src, dst):
    import re
    noise = re.compile(r"^(\x0c)?(Firefox\b|\d+ of \d+\b)")      # browser header / page footer
    lines = [l.strip().lstrip("\x0c") for l in open(src, encoding="utf-8", errors="ignore")
             if l.strip() and not noise.match(l.strip().lstrip("\x0c")) and "celestrak.org" not in l]
    out, bad, i = [], 0, 0
    while i < len(lines) - 2:
        name = lines[i]
        t1, t2 = lines[i + 1].split(), lines[i + 2].split()
        if t1[:1] == ["1"] and t2[:1] == ["2"]:
            a, b = fix1(t1), fix2(t2)
            if a and b:
                out += [name, a, b]
            else:
                bad += 1
            i += 3
        else:
            i += 1
    open(dst, "w").write("\n".join(out) + "\n")
    print(f"{len(out)//3} objects written, {bad} rejected (bad checksum/format)")

if __name__ == "__main__":
    main(*sys.argv[1:3])

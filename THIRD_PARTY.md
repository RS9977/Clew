# Third-party content

The Apache License 2.0 in `LICENSE` covers the Clew code and the files we created. It does not cover the benchmark programs in `data/benchmarks/src/`, which come from three upstream projects and keep the terms under which those projects publish them.

| Path | Upstream project | Terms |
|---|---|---|
| `data/benchmarks/src/llvmts-*` | the LLVM test suite (SingleSource and MultiSource), https://github.com/llvm/llvm-test-suite | the test suite's license (Apache License 2.0 with LLVM Exceptions, and the legacy University of Illinois/NCSA Open Source License), copied from its `LICENSE.TXT` into `data/benchmarks/licenses/llvm-test-suite-LICENSE.TXT`; programs that the test suite lists as third-party software, or whose source files carry their own terms, keep those terms (see the table below) |
| `data/benchmarks/src/cbench-*` | cBench, cTuning, https://ctuning.org/cbench | the notices in the source-file headers |
| `data/benchmarks/src/mibench-*` | MiBench, University of Michigan, http://vhosts.eecs.umich.edu/mibench/ | the `LICENSE` file in each folder and the notices in the source-file headers |

The cBench and MiBench programs are redistributed as their upstream projects publish them. Their per-folder `LICENSE` files and source-file headers are reproduced verbatim from upstream; we did not add, change or complete any license terms. Some upstream notices are informal, and some source headers refer to documents (for example a `LICENSE`, `README` or `COPYING.LIB` file) that are not part of the benchmark folders; the documents that the bzip2 and Collective Mind headers refer to are in `data/benchmarks/licenses/` (see the table below). For the terms of a program, see its upstream project and the original package it was taken from. Some upstream documentation and ancillary files are not part of the benchmark folders (for example `paper.ms` and `paper.out` of `llvmts-ms-spiff`, which its `README` mentions, `aha.pdf` of `llvmts-ms-aha` and `evalopt.ps` of `llvmts-ms-OptimizerEval`); the upstream files that remain are unchanged.

## Files that are not in this repository

Source files of four programs state no grant of permission, so this repository does not contain them. `scripts/download_benchmark_files.py` downloads them from the public repositories and commits listed in `data/benchmarks/downloads.json` (the LLVM test suite, https://github.com/ctuning/ctuning-programs and https://github.com/embecosm/mibench) and checks that they are the files used in the benchmark. The downloaded files keep their upstream terms.

## Programs with their own terms

The following programs carry terms other than the test suite's license, or conditions beyond it. Read the quoted file before you redistribute or use them, in particular for any commercial purpose.

| Program | Terms, as stated upstream | Where |
|---|---|---|
| `llvmts-ms-gnugo` | GNU General Public License, "version 1" | header of every source file (for example `findsavr.c`, lines 9–21); license text in `COPYING` in its folder and in `data/benchmarks/licenses/GPL-1.0.txt` |
| `llvmts-ms-plot2fig` | GNU General Public License; the notice does not name a version | header of every source file (for example `draw_line.c`, lines 1–15), which refers to a file named `COPYING` that is not in the folder. The texts of versions 1 and 2 are in `data/benchmarks/licenses/GPL-1.0.txt` and `GPL-2.0.txt`; both licenses say: "If the Program does not specify a version number of the license, you may choose any version ever published by the Free Software Foundation." |
| `llvmts-ms-uudecode`, `llvmts-ms-uuencode` | GNU General Public License, "version 2, or (at your option) any later version"; the same headers also carry a 1983 University of California copyright notice with its own conditions | `uudecode.c` and `uuencode.c`, lines 1–50; license text in `COPYING` in each folder and in `data/benchmarks/licenses/GPL-2.0.txt` |
| `llvmts-ms-ks` | The LLVM test suite's `MultiSource/Benchmarks/Ptrdist/LICENSE.TXT` says: "The ks program is licensed to you under the GNU General Public License," / "Version 2." The source files carry no license notice. | `data/benchmarks/licenses/Ptrdist-LICENSE.TXT` (copied from the LLVM test suite), lines 57–58; license text in `COPYING` in its folder |
| `cbench-consumer-tiff2bw`, `-tiff2dither`, `-tiff2median`, `-tiff2rgba` | `getopt.c` and `getopt.h`: GNU Library General Public License, "version 2 of the License, or (at your option) any later version" | `getopt.c`, lines 9–22, and `getopt.h`, lines 5–18; the headers refer to `COPYING.LIB`, which is not in the folders; license text in `data/benchmarks/licenses/LGPL-2.0.txt` |
| `llvmts-ms-Fhourstones-3.1` | "This software must not be sold for profit. You may redistribute if your distributees have the same rights and restrictions." | `LICENSE.txt` in its folder |
| `llvmts-ms-spiff` | "Permission is granted to copy or use this program, EXCEPT that it may not be sold for profit, the copyright notice must be reproduced on copies, and credit should be given to Bellcore where it is due." | `LICENSE.TXT` in its folder |
| `llvmts-ms-18-imp` | `L_canny.c`: "(1) It may not be sold at a profit." / "(2) This credit and notice must remain intact." / "This software may be distributed with other software by a commercial" / "vendor, provided that it is included at no additional charge." | `L_canny.c`, lines 246–261 |
| `llvmts-ms-espresso` | permission "for educational, research and non-profit purposes, without fee"; "Permission to incorporate this software into commercial products may be obtained by contacting the University of California." `copyright.h` carries another notice ("Oct Tools Distribution 4.0"): "Use and copying of this software and preparation of derivative works" / "based upon this software are permitted.  However, any distribution of" / "this software or derivative works must include the above copyright" / "notice." | `LICENSE.TXT` in its folder; `copyright.h`, lines 3–23 |
| `cbench-automotive-susan` | "This code is issued for research purposes only and remains the property of the UK Secretary of State for Defence. This code must not be passed on without this header information being kept intact. This code must not be sold." The header also states: "A UK patent has been granted" ... "UK Patent 2272285. Proprietor:" / "Secretary of State for Defence, UK. 15 January 1997". | `susan.c`, lines 22–30 |
| `mibench-telecomm-FFT` | "Do not charge any money for this source code, except for possibly a reasonable fee to cover postage, disk duplication, etc." and "Do not remove my name, e-mail address, or URL from any of the files in this collection." The same file asks: "Please keep this readme.txt file with the source and headers"; its text is in the folder as `LICENSE` and in `README`. | `LICENSE` in its folder, lines 24–33 |
| `llvmts-ms-agrep` (`.c`, `.h` and `README` files not in this repository) | "Copyright (c) 1991 Sun Wu and Udi Manber. All Rights Reserved." The folder has no license file, and the source files state no grant of permission. The LLVM test suite ships agrep in `MultiSource/Benchmarks/Prolangs-C/agrep` and does not list it as third-party software in its `LICENSE.TXT`. | line 1 of `main.c`, `asearch.c`, `asearch1.c`, `bitap.c`, `maskgen.c`, `mgrep.c`, `preprocess.c` and `sgrep.c`; the upstream distribution is described in `README` in its folder |
| `llvmts-ms-cdecl` (`cdlex.c.source` not in this repository) | `cdlex.c.source` carries this notice: "Copyright (c) 1989 AT&T" / "All Rights Reserved" / "THIS IS UNPUBLISHED PROPRIETARY SOURCE CODE OF AT&T" / "The copyright notice above does not evidence any" / "actual or intended publication of such source code." The file is the lexer generated by lex from `cdlex.l.in` in the same folder ("The output of this file is included" / "into the C file cdecl.c.", `cdlex.l.in`, lines 3–4); the notice is followed by `#pragma ident "@(#)ncform 6.8 95/02/11 SMI"` (line 1405). `cdecl.c` includes it (line 170: `#include "cdlex.c.source"`). The folder has no license file and no other source file states a grant of permission. The LLVM test suite ships cdecl, with this file, in `MultiSource/Benchmarks/Prolangs-C/cdecl` and does not list it as third-party software in its `LICENSE.TXT`. We could not establish permission to redistribute this file, so it is downloaded from the LLVM test suite. | `cdlex.c.source`, lines 1398–1403 |
| `llvmts-ms-power` | Olden: "In addition to the LLVM license, Olden has the following copyrights and restrictions:" ... "You may make copies of OLDEN for your own use and modify those copies." / "All copies of OLDEN must retain our names and copyright notice." / "You may not sell OLDEN or distribute OLDEN in conjunction with a commercial product or service without the expressed written consent of Anne Rogers and Martin Carlisle." The source files say "For copyright information, see olden_v1.0/COPYRIGHT"; that file is not in the folder or in the LLVM test suite, which gives the Olden terms in `MultiSource/Benchmarks/Olden/LICENSE.TXT` instead. | `data/benchmarks/licenses/Olden-LICENSE.TXT` (copied from the LLVM test suite), lines 3–20; `compute.c` and `power.h`, line 1 |
| McCat: `llvmts-ms-01-qbsort`, `-03-testtrie`, `-05-eks`, `-08-main`, `-12-IOtest`, `-15-trie`, `-18-imp` | "This program is free software; you can redistribute it and/or modify" / "it provided this copyright notice is maintained." (source-file headers, for example `llvmts-ms-15-trie/trie.c`, lines 2–9). The LLVM test suite's `MultiSource/Benchmarks/McCat/LICENSE.TXT` states: "The McCat benchmarks are licensed under the LLVM license (except as where noted below)." It notes that `18-imp/L_canny.c` "cannot be sold for profit" (see `llvmts-ms-18-imp` above) and that `03-testtrie/testtrie.in2` "is a copy of the GCC manual page" under the Free Software Foundation's permission notice for the manual (lines 19–43; the notice is also in `testtrie.in2`, lines 2715–2731). | `data/benchmarks/licenses/McCat-LICENSE.TXT` (copied from the LLVM test suite); the source-file headers, lines 1–9 |
| `llvmts-Benchmarks-Misc-whetstone` | "(c) Copyright 1998 Painter Engineering, Inc." / "All Rights Reserved." / "Permission is granted to use, duplicate, and" / "publish this text and program as long as it" / "includes this entire comment block and limited" / "rights reference." The file has no other text that names a limited rights reference. The LLVM test suite's `SingleSource/Benchmarks/Misc/LICENSE.TXT` says: "(c) Copyright 1998 Painter Engineering, Inc.  See source file for license details." | `whetstone.c`, lines 2–12; `data/benchmarks/licenses/SingleSource-Misc-LICENSE.TXT` (copied from the LLVM test suite), lines 8–11 |
| `llvmts-ms-8b10b` | "Copyright (c) 2002 David Wentzlaff"; permission to use, copy, modify, merge, publish, distribute, sublicense and sell, subject to: "The above  copyright notice  and this  permission notice  shall be" / "included in all copies or substantial portions of the Software." | header of `calc.c`, lines 1–23 (the same notice heads `calc.h`, `main.c`, `testbench.c` and `testbench.h`) |
| `llvmts-ms-g721encode` | "This source code is a product of Sun Microsystems, Inc. and is provided" / "for unrestricted use.  Users may copy or modify this source code without" / "charge." The README of the upstream g721 folder (not part of the benchmark folder) says: "This source code is released by Sun Microsystems, Inc. to the public domain." / "Please give your acknowledgement in product literature if this code is used" / "in your product implementation." The LLVM test suite's g721 `LICENSE.TXT` says: "Redistribution must follow the additional restrictions required by the individual files." | header of `g711.c`, lines 1–24 (the same notice heads `g721.c`, `g723_24.c`, `g723_40.c`, `g72x.c` and `g72x.h`; `encode.c` has no notice); `data/benchmarks/licenses/mediabench-g721-README.txt`, lines 9–11, and `mediabench-g721-LICENSE.TXT`, lines 3–7 (both copied from the LLVM test suite) |
| `cbench-network-patricia`, `mibench-network-patricia` (`patricia.c`, `patricia.h` and `patricia_test.c` not in this repository) | Both carry the same header: "Copyright (c) 2000" / "The Regents of the University of Michigan" / "All rights reserved", with no grant of permission. The MiBench folder also has a `LICENSE` file that says: "Matt Smart wrote this." / "No license was attached, so it is GPL'ed." The cBench folder has no license file. The two statements differ, and neither names a license version or gives the terms of the University of Michigan notice. | `patricia.c` and `patricia.h`, lines 18–20, and `patricia_test.c`, lines 24–26, in each folder; `mibench-network-patricia/LICENSE`, lines 1–5 |
| `mibench-automotive-qsort` | "It is GPL'ed." The notice names no version of the GNU General Public License and gives no copyright holder. | `mibench-automotive-qsort/LICENSE`, line 3 |
| `mibench-office-stringsearch` | "Consider public domain by author of code.  Assume GPL'ed." The notice names no version of the GNU General Public License, and its two statements differ; we do not resolve which applies. The five source files (`bmhasrch.c`, `bmhisrch.c`, `bmhsrch.c`, `pbmsrch_large.c`, `pbmsrch_small.c`) say that they are public domain. | `mibench-office-stringsearch/LICENSE`, line 1; headers of the source files, lines 6–10 |
| `cbench-bzip2` | bzip2/libbzip2 version 1.0.4 (copyright 1996–2006 Julian Seward): the source headers say "This program is released under the terms of the license contained in the file LICENSE" and ask the reader to "read the WARNING, DISCLAIMER and PATENTS sections in the README file." Neither file is in the folder; the `LICENSE` and `README` of the bzip2 1.0.4 release are in `data/benchmarks/licenses/bzip2-1.0.4-LICENSE` and `bzip2-1.0.4-README`. Nine of the ten bzip2 source files in the folder are byte-identical to the 1.0.4 release; `bzip2.c` differs from it (the cBench version). | header of `blocksort.c`, `bzip2.c`, `bzlib.c`, `bzlib.h`, `bzlib_private.h`, `compress.c`, `crctable.c`, `decompress.c`, `huffman.c` and `randtable.c` (for example `bzip2.c`, lines 9–17) |
| `ctuning-rtl.c` in `cbench-automotive-qsort1`, `cbench-bzip2`, `cbench-consumer-jpeg-c`, `cbench-consumer-jpeg-d`, `cbench-consumer-tiff2bw`, `cbench-consumer-tiff2dither`, `cbench-consumer-tiff2median`, `cbench-consumer-tiff2rgba`, `cbench-network-patricia`, `cbench-telecom-crc32` | Collective Tuning Run-Time, "Part of Collective Mind": "See cM LICENSE.txt for licensing details." / "See cM Copyright.txt for copyright details." The header does not name a Collective Mind release. The `LICENSE.txt` and `COPYRIGHT.txt` of the Collective Mind (cM) 1.0 releases, with the `LICENSE.cM.BSD.txt` and `LICENSE.OpenME.LGPL.txt` that `LICENSE.txt` refers to, are in `data/benchmarks/licenses/CollectiveMind-*`; they are identical in the two releases we checked (see the table at the end). | `ctuning-rtl.c`, lines 3–9, in each folder named |
| `llvmts-Benchmarks-Misc-evalloop` | The LLVM test suite's `SingleSource/Benchmarks/Misc/LICENSE.TXT` says: "This is licensed under the Python Software Foundation License Version 2." / "See https://www.python.org/download/releases/2.7/license/". The source file has no notice. The `LICENSE` file of Python 2.7, which holds that license, is in `data/benchmarks/licenses/Python-2.7-LICENSE.txt`; the PSF copyright line quoted in its clause 2 lists the years 2001 to 2010, and the one on the linked page lists 2001 to 2006. | `data/benchmarks/licenses/SingleSource-Misc-LICENSE.TXT`, lines 22–25; `data/benchmarks/licenses/Python-2.7-LICENSE.txt` |
| `llvmts-gcc-c-torture-execute-vfprintf-1`, `llvmts-gcc-c-torture-execute-vprintf-1` | From the GCC testsuite, `gcc/testsuite/gcc.c-torture/execute`; both files are identical to those of GCC 14.4.0. The files themselves carry no license statement, and we found none for them in the GCC testsuite. The README of the GCC distribution says: "The GNU Compiler Collection is free software.  See the files whose names start with COPYING for copying permission." The LLVM test suite's `LICENSE.TXT` for its copy of the directory says: "The testcases in this directory are covered by the GPL. See the files whose names start with COPYING for copying permission." Neither statement names a version for these two files; the files named `COPYING` and `COPYING3` in both places are the GNU General Public License versions 2 and 3. | `data/benchmarks/licenses/gcc-c-torture-LICENSE.TXT`, `data/benchmarks/licenses/GCC-14.4.0-README.txt`; license texts in `data/benchmarks/licenses/GPL-2.0.txt` and `GPL-3.0.txt` |
| `llvmts-Benchmarks-Misc-fbench` | "This  program may be used, distributed, and modified freely as" / "long as the origin information is preserved." | `fbench.c`, lines 1–13 |
| `llvmts-Benchmarks-Misc-richards_benchmark` | The LLVM test suite's `SingleSource/Benchmarks/Misc/LICENSE.TXT` says: "This benchmark is licensed to you under the LLVM license.  It was written by" / "M. Richards and M. J. Jordan." | `data/benchmarks/licenses/SingleSource-Misc-LICENSE.TXT`, lines 1–5 |
| `cbench-automotive-qsort1` | `qsort.c`: "Copyright (C) 2002 Michael Ringgaard. All rights reserved.", with permission to redistribute and use in source and binary forms under three conditions (keep the notice in source; reproduce it in the documentation or other materials of binary distributions; no endorsement with the names of the project or its contributors). `qsort_large.c` has no notice; it is a modified version of the MiBench file of the same name, for which MiBench says "It is GPL'ed." (see `mibench-automotive-qsort`). | `qsort.c`, lines 6–31; `mibench-automotive-qsort/LICENSE`, line 3 |
| `cbench-network-dijkstra` | The source file has no notice, and the folder has no license file. It is a modified version of the MiBench program `dijkstra`; the `LICENSE` of that program in the LLVM test suite's copy of MiBench says: "Matt hacked this together." / "It is GPL'ed." It names no version of the GNU General Public License. | https://raw.githubusercontent.com/llvm/llvm-test-suite/13998c2c139945ac172c3cc3cd9aa28f8651dcb2/MultiSource/Benchmarks/MiBench/network-dijkstra/LICENSE |
| `cbench-automotive-bitcount` | `bitcnt_3.c`, `bitcnt_4.c`, `bitcnts.c`, `bitfiles.c`, `bitops.h`, `bitstrng.c`, `bstr_i.c` and `conio.h` each state that they are public domain (for example `bitcnt_4.c`: "public domain by Bob Stout"). `bitarray.c`, `bitcnt_1.c`, `bitcnt_2.c`, `extkword.h` and `sniptype.h` have no such statement. The `LICENSE` of this program in the LLVM test suite's copy of MiBench says: "From http://www.snippets.org/." / "This code is FREE with no restrictions." | headers of the files named, lines 6–7; https://raw.githubusercontent.com/llvm/llvm-test-suite/13998c2c139945ac172c3cc3cd9aa28f8651dcb2/MultiSource/Benchmarks/MiBench/automotive-bitcount/LICENSE |
| `mibench-automotive-basicmath`, `mibench-telecomm-CRC32` | "From http://www.snippets.org/." / "This code is FREE with no restrictions." In `mibench-automotive-basicmath`, `cubic.c` also says "public domain by Ross Cottrell". | `LICENSE` in each folder; `cubic.c`, line 5 |
| `cbench-telecom-crc32`, `mibench-telecomm-CRC32` | "Copyright (C) 1986 Gary S. Brown.  You may use this program, or" / "code or tables extracted from it, as desired without restriction." | `crc_32.c`, lines 28–29, in each folder |
| `llvmts-ms-aha` | "A Programmer's Assistant is licensed under the LLVM license with the following" / "additional copyright:" / "Copyright (C) 2002 by Henry S. Warren, Jr." | `LICENSE.TXT` in its folder |
| `llvmts-ms-sgefa` | "The SGEFA program is licensed to you under the LLVM license, with the following" / "additional disclaimer:" (a disclaimer of the United States Government and the University of California, which also says that the views expressed "shall not be  used for advertising or product" / "endorsement purposes"). | `LICENSE.TXT` and `READ.ME` in its folder |
| `llvmts-ms-OptimizerEval` | "This code is provided under the LLVM license.  It was written by Preston" / "Briggs" | `LICENSE.TXT` in its folder |
| `llvmts-ms-RSBench`, `llvmts-ms-SimpleMOC` | MIT License: "Copyright (c) 2013 Argonne National Laboratory" (RSBench), "Copyright (c) 2014 John Tramm" (SimpleMOC) | `LICENSE` in each folder |
| `llvmts-ms-miniGMG` | "miniGMG, Copyright (c) 2014, The Regents of the University of California, through Lawrence Berkeley National Laboratory", with permission to redistribute and use in source and binary forms under three conditions, and a grant to the laboratory for enhancements that are made available without a separate written license | `LICENSE` in its folder |

The notices of `llvmts-ms-ft`, `llvmts-ms-siod`, `cbench-security-blowfish` and the ADPCM, JPEG and TIFF programs are in the next section.

The source files of the following programs carry no copyright or license notice, and the license files of the LLVM test suite have no entry for them by name. The test suite distributes them under the license in the first table:

* `llvmts-Benchmarks-BenchmarkGame-n-body` ("contributed by Christoph Bauer") and `-partialsums` ("contributed by Greg Buchholz"), from the Computer Language Shootout, http://shootout.alioth.debian.org/;
* `llvmts-Benchmarks-Misc-flops-1` to `-flops-4` (Al Aburto), `llvmts-Benchmarks-Misc-himenobmtxpa` ("written by Ryutaro HIMENO"), `llvmts-Benchmarks-Misc-mandel`, `-mandel-2` and `-matmul_f64_4x4`; the test suite's list of software with additional or alternate terms names their directory, `SingleSource/Benchmarks/Misc`, but the `LICENSE.TXT` of that directory does not mention them;
* `llvmts-Benchmarks-McGill-chomp`, `-exptree` ("Pierre Ouellet") and `-misr`;
* `llvmts-Benchmarks-Stanford-Oscar`, `-Puzzle` and `-Towers`;
* `llvmts-Regression-C-casts` and `-uint64_to_float`;
* the `llvmts-UnitTests-*` programs other than `llvmts-UnitTests-Integer-general-test` and `-Integer-list` (whose files name the LLVM license); `2005-05-11-Popcount-ffs-fls.c` says that its first three reference functions "were taken from" two files at http://www.hackersdelight.org/HDcode/;
* `llvmts-Vector-SSE-sse.expandfft` and `-sse.stepfft` (W. Petersen, ETHZ);
* `llvmts-ms-allroots`, `llvmts-ms-drop3`, `llvmts-ms-five11` and `llvmts-ms-fixoutput`.

## Notices reproduced from the benchmark sources

The following notices ask that they appear in the documentation that accompanies the software. They are copied verbatim from the source files named with each one; the source files themselves are unchanged.

The JPEG files also state: "This file is part of the Independent JPEG Group's software. For conditions of distribution and use, see the accompanying README file." (for example `cbench-consumer-jpeg-c/rdppm.c`, lines 5–6). The JPEG programs are release 6a of the Independent JPEG Group's software (`jversion.h`: `"6a  7-Feb-96"`). The README of that release is in `data/benchmarks/licenses/IJG-README.txt`, copied verbatim from the release archive; its conditions are under LEGAL ISSUES (lines 110–193). Its condition (1) reads: "If any part of the source code for this software is distributed, then this README file must be included, with this copyright and no-warranty notice unaltered; and any additions, deletions, or changes to the original files must be clearly indicated in accompanying documentation." Compared with the files of the release archive, the cBench folders `cbench-consumer-jpeg-c` and `cbench-consumer-jpeg-d` differ as follows (we did not change these files): in `cbench-consumer-jpeg-c`, `cjpeg.c`, `jcmainct.c` and `jdmainct.c` differ from the release, and `ctuning-rtl.c`, `jconfig.h` and the input `data.ppm` are not in the release; in `cbench-consumer-jpeg-d`, `djpeg.c`, `jcmainct.c` and `jdmainct.c` differ from the release, and `ctuning-rtl.c`, `jconfig.h` and the input `data.jpg` are not in the release. The other 63 files of each folder are identical to the release. The release has further files that are not in the folders.

Other licenses in the benchmark that ask for notices in the documentation of binary redistributions (for example `llvmts-ms-miniGMG/LICENSE`, and the headers of `llvmts-ms-uudecode/uudecode.c`, `llvmts-ms-uuencode/uuencode.c` and `cbench-automotive-qsort1/qsort.c`) are in the folders named.

### ADPCM encoder and decoder: `adpcm.c`

From `cbench-telecom-adpcm-c/adpcm.c`, lines 1–23; the same notice is in `cbench-telecom-adpcm-d/adpcm.c`.

```text
/***********************************************************
Copyright 1992 by Stichting Mathematisch Centrum, Amsterdam, The
Netherlands.

                        All Rights Reserved

Permission to use, copy, modify, and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appear in all copies and that
both that copyright notice and this permission notice appear in
supporting documentation, and that the names of Stichting Mathematisch
Centrum or CWI not be used in advertising or publicity pertaining to
distribution of the software without specific, written prior permission.

STICHTING MATHEMATISCH CENTRUM DISCLAIMS ALL WARRANTIES WITH REGARD TO
THIS SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS, IN NO EVENT SHALL STICHTING MATHEMATISCH CENTRUM BE LIABLE
FOR ANY SPECIAL, INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT
OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

******************************************************************/
```

### ADPCM encoder and decoder: `libst.h`

From `cbench-telecom-adpcm-c/libst.h`, lines 1–11; the same notice is in `cbench-telecom-adpcm-d/libst.h`.

```text
/* libst.h - include file for portable sound tools library
**
** Copyright (C) 1989 by Jef Poskanzer.
**
** Permission to use, copy, modify, and distribute this software and its
** documentation for any purpose and without fee is hereby granted, provided
** that the above copyright notice appear in all copies and that both that
** copyright notice and this permission notice appear in supporting
** documentation.  This software is provided "as is" without express or
** implied warranty.
*/
```

### JPEG encoder and decoder: PBMPLUS notice in `rdppm.c` and `rdcolmap.c`

From `cbench-consumer-jpeg-c/rdppm.c`, lines 26–36; the same notice is in `cbench-consumer-jpeg-d/rdcolmap.c`, lines 28–38.

```text
/* Portions of this code are based on the PBMPLUS library, which is:
**
** Copyright (C) 1988 by Jef Poskanzer.
**
** Permission to use, copy, modify, and distribute this software and its
** documentation for any purpose and without fee is hereby granted, provided
** that the above copyright notice appear in all copies and that both that
** copyright notice and this permission notice appear in supporting
** documentation.  This software is provided "as is" without express or
** implied warranty.
*/
```

### JPEG encoder: `rdgif.c`

From `cbench-consumer-jpeg-c/rdgif.c`, lines 23–40.

```text
/*
 * This code is loosely based on giftoppm from the PBMPLUS distribution
 * of Feb. 1991.  That file contains the following copyright notice:
 * +-------------------------------------------------------------------+
 * | Copyright 1990, David Koblas.                                     |
 * |   Permission to use, copy, modify, and distribute this software   |
 * |   and its documentation for any purpose and without fee is hereby |
 * |   granted, provided that the above copyright notice appear in all |
 * |   copies and that both that copyright notice and this permission  |
 * |   notice appear in supporting documentation.  This software is    |
 * |   provided "as is" without express or implied warranty.           |
 * +-------------------------------------------------------------------+
 *
 * We are also required to state that
 *    "The Graphics Interchange Format(c) is the Copyright property of
 *    CompuServe Incorporated. GIF(sm) is a Service Mark property of
 *    CompuServe Incorporated."
 */
```

### JPEG decoder: `wrgif.c`

From `cbench-consumer-jpeg-d/wrgif.c`, lines 20–37.

```text
/*
 * This code is loosely based on ppmtogif from the PBMPLUS distribution
 * of Feb. 1991.  That file contains the following copyright notice:
 *    Based on GIFENCODE by David Rowley <mgardi@watdscu.waterloo.edu>.
 *    Lempel-Ziv compression based on "compress" by Spencer W. Thomas et al.
 *    Copyright (C) 1989 by Jef Poskanzer.
 *    Permission to use, copy, modify, and distribute this software and its
 *    documentation for any purpose and without fee is hereby granted, provided
 *    that the above copyright notice appear in all copies and that both that
 *    copyright notice and this permission notice appear in supporting
 *    documentation.  This software is provided "as is" without express or
 *    implied warranty.
 *
 * We are also required to state that
 *    "The Graphics Interchange Format(c) is the Copyright property of
 *    CompuServe Incorporated. GIF(sm) is a Service Mark property of
 *    CompuServe Incorporated."
 */
```

### TIFF programs: libtiff notice

From `cbench-consumer-tiff2bw/t4.h`, lines 3–25. The same permission notice, with the copyright years listed below, is in the libtiff files (`t4.h`, `tif_*.c`, `tif_*.h`, `tiff.h`, `tiffcomp.h`, `tiffconf.h`, `tiffio.h`, `tiffiop.h`) and in `tiff2bw.c`, `tiff2rgba.c` and `tiffdither.c` of `cbench-consumer-tiff2bw`, `-tiff2dither`, `-tiff2median` and `-tiff2rgba`. `port.h`, `uvcode.h` and `tif_fax3sm.c` in each folder, and `tiffmedian.c` in `cbench-consumer-tiff2rgba`, carry no copyright notice.

```text
/*
 * Copyright (c) 1988-1997 Sam Leffler
 * Copyright (c) 1991-1997 Silicon Graphics, Inc.
 *
 * Permission to use, copy, modify, distribute, and sell this software and
 * its documentation for any purpose is hereby granted without fee, provided
 * that (i) the above copyright notices and this permission notice appear in
 * all copies of the software and related documentation, and (ii) the names of
 * Sam Leffler and Silicon Graphics may not be used in any advertising or
 * publicity relating to the software without the specific, prior written
 * permission of Sam Leffler and Silicon Graphics.
 *
 * THE SOFTWARE IS PROVIDED "AS-IS" AND WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS, IMPLIED OR OTHERWISE, INCLUDING WITHOUT LIMITATION, ANY
 * WARRANTY OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 *
 * IN NO EVENT SHALL SAM LEFFLER OR SILICON GRAPHICS BE LIABLE FOR
 * ANY SPECIAL, INCIDENTAL, INDIRECT OR CONSEQUENTIAL DAMAGES OF ANY KIND,
 * OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER OR NOT ADVISED OF THE POSSIBILITY OF DAMAGE, AND ON ANY THEORY OF
 * LIABILITY, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THIS SOFTWARE.
 */
```

The copyright lines of this notice in the libtiff files, as they appear in the headers (each pair is in a group of files):

```text
 * Copyright (c) 1988-1997 Sam Leffler
 * Copyright (c) 1991-1997 Silicon Graphics, Inc.

 * Copyright (c) 1990-1997 Sam Leffler
 * Copyright (c) 1991-1997 Silicon Graphics, Inc.

 * Copyright (c) 1991-1997 Sam Leffler
 * Copyright (c) 1991-1997 Silicon Graphics, Inc.

 * Copyright (c) 1992-1997 Sam Leffler
 * Copyright (c) 1992-1997 Silicon Graphics, Inc.

 * Copyright (c) 1994-1997 Sam Leffler
 * Copyright (c) 1994-1997 Silicon Graphics, Inc.

 * Copyright (c) 1995-1997 Sam Leffler
 * Copyright (c) 1995-1997 Silicon Graphics, Inc.
```

### TIFF programs: `tif_luv.c`

From `cbench-consumer-tiff2bw/tif_luv.c`, lines 1–23; the same notice is in `tif_luv.c` of the other three TIFF folders.

```text
/*
 * Copyright (c) 1997 Greg Ward Larson
 * Copyright (c) 1997 Silicon Graphics, Inc.
 *
 * Permission to use, copy, modify, distribute, and sell this software and
 * its documentation for any purpose is hereby granted without fee, provided
 * that (i) the above copyright notices and this permission notice appear in
 * all copies of the software and related documentation, and (ii) the names of
 * Sam Leffler, Greg Larson and Silicon Graphics may not be used in any
 * advertising or publicity relating to the software without the specific,
 * prior written permission of Sam Leffler, Greg Larson and Silicon Graphics.
 *
 * THE SOFTWARE IS PROVIDED "AS-IS" AND WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS, IMPLIED OR OTHERWISE, INCLUDING WITHOUT LIMITATION, ANY
 * WARRANTY OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 *
 * IN NO EVENT SHALL SAM LEFFLER, GREG LARSON OR SILICON GRAPHICS BE LIABLE
 * FOR ANY SPECIAL, INCIDENTAL, INDIRECT OR CONSEQUENTIAL DAMAGES OF ANY KIND,
 * OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER OR NOT ADVISED OF THE POSSIBILITY OF DAMAGE, AND ON ANY THEORY OF
 * LIABILITY, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THIS SOFTWARE.
 */
```

### TIFF programs: `tif_pixarlog.c`

From `cbench-consumer-tiff2bw/tif_pixarlog.c`, lines 1–23; the same notice is in `tif_pixarlog.c` of the other three TIFF folders.

```text
/*
 * Copyright (c) 1996-1997 Sam Leffler
 * Copyright (c) 1996 Pixar
 *
 * Permission to use, copy, modify, distribute, and sell this software and
 * its documentation for any purpose is hereby granted without fee, provided
 * that (i) the above copyright notices and this permission notice appear in
 * all copies of the software and related documentation, and (ii) the names of
 * Pixar, Sam Leffler and Silicon Graphics may not be used in any advertising or
 * publicity relating to the software without the specific, prior written
 * permission of Pixar, Sam Leffler and Silicon Graphics.
 *
 * THE SOFTWARE IS PROVIDED "AS-IS" AND WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS, IMPLIED OR OTHERWISE, INCLUDING WITHOUT LIMITATION, ANY
 * WARRANTY OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 *
 * IN NO EVENT SHALL PIXAR, SAM LEFFLER OR SILICON GRAPHICS BE LIABLE FOR
 * ANY SPECIAL, INCIDENTAL, INDIRECT OR CONSEQUENTIAL DAMAGES OF ANY KIND,
 * OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER OR NOT ADVISED OF THE POSSIBILITY OF DAMAGE, AND ON ANY THEORY OF
 * LIABILITY, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THIS SOFTWARE.
 */
```

### `llvmts-ms-ft`

From `llvmts-ms-ft/Fsanity.c`, lines 4–19. The same notice is in `Fheap.c`, `Fheap.h`, `Fsanity.h`, `Fstruct.h`, `ft.c`, `graph.c`, `graph.h`, `item.c` and `item.h` of the same folder. The LLVM test suite's `MultiSource/Benchmarks/Ptrdist/LICENSE.TXT` (in `data/benchmarks/licenses/Ptrdist-LICENSE.TXT`, lines 22–54) says that the program "is covered by the LLVM license and has the following" / "additional copyrights and restrictions:", and lists this notice and a 1983 notice of the Regents of the University of California, which asks that documentation, advertising materials and other materials related to distribution and use "acknowledge that the software was developed" / "by the University of California, Berkeley."

```text
 * The author of this software is Alain K\"{a}gi.
 *
 * Copyright (c) 1993 by Alain K\"{a}gi and the University of Wisconsin
 * Board of Trustees.
 *
 * Permission to use, copy, modify, and distribute this software for any
 * purpose without fee is hereby granted, provided that this entire notice
 * is included in all copies of any software which is or includes a copy
 * or modification of this software and in all copies of the supporting
 * documentation for such software.
 *
 * THIS SOFTWARE IS BEING PROVIDED "AS IS", WITHOUT ANY EXPRESS OR IMPLIED
 * WARRANTY.  IN PARTICULAR, NEITHER THE AUTHOR NOR THE UNIVERSITY OF
 * WISCONSIN MAKE ANY REPRESENTATION OR WARRANTY OF ANY KIND CONCERNING
 * THE MERCHANTABILITY OF THIS SOFTWARE OR ITS FITNESS FOR ANY PARTICULAR
 * PURPOSE.
```

### `llvmts-ms-siod`

From `llvmts-ms-siod/LICENSE.TXT`, lines 1–24; the same notice is in `slib.c`, lines 1–23. `trace.c` names another holder: "COPYRIGHT (c) 1992-1994 BY" / "MITECH CORPORATION, ACTON, MASSACHUSETTS." / "See the source file SLIB.C for more information."

```text
SIOD (Scheme in One {Defun,Day}) by George J. Carrette
is licensed under the following license:

------------------------------------------------------------------------------

 *                      COPYRIGHT (c) 1988-1997 BY                          *
 *        PARADIGM ASSOCIATES INCORPORATED, CAMBRIDGE, MASSACHUSETTS.       *
 *			   ALL RIGHTS RESERVED                              *

Permission to use, copy, modify, distribute and sell this software
and its documentation for any purpose and without fee is hereby
granted, provided that the above copyright notice appear in all copies
and that both that copyright notice and this permission notice appear
in supporting documentation, and that the name of Paradigm Associates
Inc not be used in advertising or publicity pertaining to distribution
of the software without specific, written prior permission.

PARADIGM DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE, INCLUDING
ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS, IN NO EVENT SHALL
PARADIGM BE LIABLE FOR ANY SPECIAL, INDIRECT OR CONSEQUENTIAL DAMAGES OR
ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS
SOFTWARE.
```

### `cbench-security-blowfish`

From `cbench-security-blowfish/bf_cbc.c`, lines 1–57; the same notice, after a first line with the file name, heads `bf_cfb64.c`, `bf_ecb.c`, `bf_enc.c`, `bf_locl.h`, `bf_ofb64.c`, `bf_pi.h`, `bf_skey.c` and `blowfish.h`. It asks that Eric Young be given attribution as the author of the parts of the library used (lines 18–21): the Blowfish implementation in this folder was written by Eric Young.

```text
/* crypto/bf/bf_cbc.c */
/* Copyright (C) 1995-1997 Eric Young (eay@mincom.oz.au)
 * All rights reserved.
 *
 * This package is an SSL implementation written
 * by Eric Young (eay@mincom.oz.au).
 * The implementation was written so as to conform with Netscapes SSL.
 *
 * This library is free for commercial and non-commercial use as long as
 * the following conditions are aheared to.  The following conditions
 * apply to all code found in this distribution, be it the RC4, RSA,
 * lhash, DES, etc., code; not just the SSL code.  The SSL documentation
 * included with this distribution is covered by the same copyright terms
 * except that the holder is Tim Hudson (tjh@mincom.oz.au).
 *
 * Copyright remains Eric Young's, and as such any Copyright notices in
 * the code are not to be removed.
 * If this package is used in a product, Eric Young should be given attribution
 * as the author of the parts of the library used.
 * This can be in the form of a textual message at program startup or
 * in documentation (online or textual) provided with the package.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 * 3. All advertising materials mentioning features or use of this software
 *    must display the following acknowledgement:
 *    "This product includes cryptographic software written by
 *     Eric Young (eay@mincom.oz.au)"
 *    The word 'cryptographic' can be left out if the rouines from the library
 *    being used are not cryptographic related :-).
 * 4. If you include any Windows specific code (or a derivative thereof) from
 *    the apps directory (application code) you must include an acknowledgement:
 *    "This product includes software written by Tim Hudson (tjh@mincom.oz.au)"
 *
 * THIS SOFTWARE IS PROVIDED BY ERIC YOUNG ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 *
 * The licence and distribution terms for any publically available version or
 * derivative of this code cannot be changed.  i.e. this code cannot simply be
 * copied and put under another distribution licence
 * [including the GNU Public Licence.]
 */
```

## License texts and weights

The GPL and LGPL texts in `data/benchmarks/licenses/` are the standard texts published by the Free Software Foundation, copied verbatim; `GPL-3.0.txt` is the file `COPYING3` of GCC 14.4.0, https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-14.4.0/COPYING3.

The other files in `data/benchmarks/licenses/` are copied verbatim from their upstream sources:

| File | Source |
|---|---|
| `llvm-test-suite-LICENSE.TXT` | `LICENSE.TXT` of the LLVM test suite, https://github.com/llvm/llvm-test-suite |
| `Olden-LICENSE.TXT` | https://raw.githubusercontent.com/llvm/llvm-test-suite/d4ab52105d7400f270c29fc223713c8662a692b0/MultiSource/Benchmarks/Olden/LICENSE.TXT |
| `McCat-LICENSE.TXT` | https://raw.githubusercontent.com/llvm/llvm-test-suite/d4ab52105d7400f270c29fc223713c8662a692b0/MultiSource/Benchmarks/McCat/LICENSE.TXT |
| `SingleSource-Misc-LICENSE.TXT` | https://raw.githubusercontent.com/llvm/llvm-test-suite/d4ab52105d7400f270c29fc223713c8662a692b0/SingleSource/Benchmarks/Misc/LICENSE.TXT |
| `mediabench-g721-LICENSE.TXT` | https://raw.githubusercontent.com/llvm/llvm-test-suite/d4ab52105d7400f270c29fc223713c8662a692b0/MultiSource/Benchmarks/mediabench/g721/LICENSE.TXT |
| `mediabench-g721-README.txt` | https://raw.githubusercontent.com/llvm/llvm-test-suite/d4ab52105d7400f270c29fc223713c8662a692b0/MultiSource/Benchmarks/mediabench/g721/README |
| `Ptrdist-LICENSE.TXT` | https://raw.githubusercontent.com/llvm/llvm-test-suite/13998c2c139945ac172c3cc3cd9aa28f8651dcb2/MultiSource/Benchmarks/Ptrdist/LICENSE.TXT |
| `gcc-c-torture-LICENSE.TXT` | https://raw.githubusercontent.com/llvm/llvm-test-suite/13998c2c139945ac172c3cc3cd9aa28f8651dcb2/SingleSource/Regression/C/gcc-c-torture/execute/LICENSE.TXT |
| `GCC-14.4.0-README.txt` | `README` at the top of the GCC 14.4.0 sources, https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-14.4.0/README |
| `Python-2.7-LICENSE.txt` | `LICENSE` of Python 2.7, https://raw.githubusercontent.com/python/cpython/v2.7/LICENSE |
| `IJG-README.txt` | `jpeg-6a/README` in https://www.ijg.org/files/jpegsrc.v6a.tar.gz (SHA-256 of the archive: `0e963fdd29d5049f61f3dc137bdc9437473a0ad505dbcfc8925f0fcad46c5929`) |
| `bzip2-1.0.4-LICENSE`, `bzip2-1.0.4-README` | `bzip2-1.0.4/LICENSE` and `bzip2-1.0.4/README` in https://sourceware.org/pub/bzip2/bzip2-1.0.4.tar.gz (SHA-256 of the archive: `f41c3898fbd53e68e0b052418960e538813cc98afcd72b2b604079d8de3e529c`) |
| `CollectiveMind-LICENSE.txt`, `CollectiveMind-COPYRIGHT.txt`, `CollectiveMind-LICENSE.cM.BSD.txt`, `CollectiveMind-LICENSE.OpenME.LGPL.txt` | `LICENSE.txt`, `COPYRIGHT.txt`, `LICENSE.cM.BSD.txt` and `LICENSE.OpenME.LGPL.txt` at the top of https://downloads.sourceforge.net/project/c-mind/cm-1.0.2318-beta.tar.gz (SHA-256 of the archive: `cdf77ab754fd26f855c71bcb5ec495b5bb04c5fb33747207e617d6d4dcd3b77b`); the same four files in https://downloads.sourceforge.net/project/c-mind/cm-1.0.3121-beta.tar.gz (SHA-256: `e62414fdf32c5010ba11b49207be5cf46941fa1d0c7cc0a35ffedc285fb257e9`) are byte-identical. `LICENSE.txt` says that OpenME uses "standard LGPL v3 license; see LICENSE.OpenME.LGPL.txt", and that file holds the text of the GNU Lesser General Public License version 2.1; both are reproduced as published. |

The weights on Hugging Face (`RS9977/Clew`) include trained adapters built on Qwen2.5-Coder-1.5B, which is released under the Apache License 2.0.

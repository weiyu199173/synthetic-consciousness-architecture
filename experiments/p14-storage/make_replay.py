#!/usr/bin/env python3
"""Reuse exactly the native core; only the entry point is replaced for diagnostic replay."""
import pathlib,sys
src=pathlib.Path(__file__).parent/'src/main.rt'
print(src.read_text().split('fn main() {')[0]+'''fn main() {
    let w=weights();header(&w);
    for encoding in 0..2 {for maintenance in 0..3 {
        for seed in [120001,120011,120015,120027,120028] {replay(&w,0,0,encoding,maintenance,0,8,seed);}
    }}
}
''',end='')

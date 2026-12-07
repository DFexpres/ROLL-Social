import os

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--base_path")
parser.add_argument("--bin_path")
parser.add_argument("--hf_path")
args = parser.parse_args()

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

config = AutoConfig.from_pretrained(args.base_path)
dtype = getattr(config, 'torch_dtype')
print(f'base model in {dtype}')

model = AutoModelForCausalLM.from_pretrained(args.bin_path)
model.to(dtype)
model.save_pretrained(args.hf_path)
tokenizer = AutoTokenizer.from_pretrained(args.bin_path)
tokenizer.save_pretrained(args.hf_path)
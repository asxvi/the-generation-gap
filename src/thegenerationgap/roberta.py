"""
fine tuned RoBERTa detector, the transformer check on the TF-IDF results.
self contained (no thegenerationgap imports outside export) so it runs on a Colab GPU
	!python roberta.py extension.csv roberta_extension.csv
	!python roberta.py main.csv roberta_main.csv
output has the columns of extension.csv, so plot.plot_grids and model.transfer_type work on it
"""

import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

GENERATORS = ["gpt2", "gpt3", "chatgpt", "gpt4", "gpt4o", "gpt5", "gpt6"]   # ordered
EPOCHS, LR, BATCH, MAX_LEN = 2, 2e-5, 32, 256   # standard fine tuning recipe, not tuned. 100 words fit in 256 tokens


def export(out="data/roberta"):
	""" the main and extension datasets with each row's split from model.build_data_split, as csv for upload """
	from pathlib import Path
	from thegenerationgap import ingest, model
	Path(out).mkdir(parents=True, exist_ok=True)

	df = ingest.load()
	train_ids = set(model.build_data_split(df)[0]["source_id"])
	for name, d in [("main", df), ("extension", ingest.load(generated=True, markdown=False))]:
		d = d.assign(split=np.where(d["source_id"].isin(train_ids), "train", "test"))
		d[["source_id", "model", "domain", "is_ai", "text", "split"]].to_csv(f"{out}/{name}.csv", index=False)


def human_vs(df, gen):
	d = df[df["model"].isin(["human", gen])]
	return d["text"], d["is_ai"]


def bootstrap(y, pred, prob, groups, n=1000, seed=0):
	""" copy of model.bootstrap, 95% intervals resampling whole prompts. copied so this file runs alone """
	y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob)
	_, g = np.unique(groups, return_inverse=True)
	k = g.max() + 1
	correct = pred == y
	rng = np.random.default_rng(seed)

	accs, aucs = [], []
	for _ in range(n):
		w = np.bincount(rng.integers(0, k, k), minlength=k)[g]
		accs.append(np.average(correct, weights=w))
		aucs.append(roc_auc_score(y, prob, sample_weight=w))

	acc_lo, acc_hi = np.percentile(accs, [2.5, 97.5])
	auc_lo, auc_hi = np.percentile(aucs, [2.5, 97.5])
	return {"acc_lo": acc_lo, "acc_hi": acc_hi, "auroc_lo": auc_lo, "auroc_hi": auc_hi}


def encode(tok, texts):
	enc = tok(list(texts), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
	return enc["input_ids"], enc["attention_mask"]


def fit(name, x, y, device):
	""" fine tune name on one human vs generator training set """
	torch.manual_seed(0)   # same classifier head init and batch order for every generator
	tok = AutoTokenizer.from_pretrained(name)
	net = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)

	loader = DataLoader(TensorDataset(*encode(tok, x), torch.tensor(y.values)), batch_size=BATCH, shuffle=True)
	opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
	steps = EPOCHS * len(loader)
	sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
	cuda = device.type == "cuda"
	scaler = torch.amp.GradScaler("cuda", enabled=cuda)   # fp16 on the GPU, about twice as fast

	net.train()
	for _ in range(EPOCHS):
		for ids, mask, labels in loader:
			with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
				loss = net(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
			opt.zero_grad()
			scaler.scale(loss).backward()
			scaler.step(opt)
			scaler.update()
			sched.step()

	return tok, net


@torch.no_grad()
def predict(tok, net, texts, device):
	""" probability of AI for each text """
	net.eval()
	ids, mask = encode(tok, texts)
	probs = []
	for i in range(0, len(ids), 128):
		logits = net(input_ids=ids[i:i + 128].to(device), attention_mask=mask[i:i + 128].to(device)).logits
		probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
	return torch.cat(probs).numpy()


def run(path, out, name="roberta-base"):
	""" one fine tuned detector per train generator, scored on every test generator, like model.sweep """
	device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
	df = pd.read_csv(path)
	train, test = df[df["split"] == "train"], df[df["split"] == "test"]
	gens = [g for g in GENERATORS if g in set(df["model"])]

	rows = []
	for g1 in gens:
		print(time.strftime("%H:%M:%S"), "train", g1, "on", device, flush=True)
		tok, net = fit(name, *human_vs(train, g1), device)
		prob = pd.Series(predict(tok, net, test["text"], device), index=test.index)   # every test row once

		for g2 in gens:
			part = test[test["model"].isin(["human", g2])]
			y, p = part["is_ai"], prob[part.index]
			pred = (p > 0.5).astype(int)
			rows.append({"detector": "roberta", "train_gen": g1, "test_gen": g2,
						 "acc": accuracy_score(y, pred), "auroc": roc_auc_score(y, p),
						 "recall_human": recall_score(y, pred, pos_label=0), "recall_ai": recall_score(y, pred, pos_label=1),
						 **bootstrap(y, pred, p, part["source_id"])})

		pd.DataFrame(rows).to_csv(out, index=False)   # after every generator, so a dropped session keeps what finished

	return pd.DataFrame(rows)


if __name__ == "__main__":
	if sys.argv[1] == "export":
		export()
	else:
		run(*sys.argv[1:])

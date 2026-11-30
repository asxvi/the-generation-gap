from thegenerationgap import ingest, model

from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from openai import OpenAI


# name in our data -> API id, lowest reasoning effort (None = not a reasoning model), USD per 1M input and output tokens
MODELS = {"gpt4o": ("gpt-4o", None, (2.50, 10.0)),
          "gpt5": ("gpt-5", "minimal", (1.25, 10.0)),
          "gpt6": ("gpt-6.1-terra", "none", (1.00, 5.00))}
OUT_DIR = ingest.DATA_DIR / "generated"
MAX_TOKENS = 250   # gpt-5 uses about 1.6 tokens per word, we keep the first 100 words


def prompts(source_ids) -> pd.DataFrame:
    """ get RAID chat template prompt (the one ChatGPT and GPT-4 got) for each source_id """
    with ingest.connect(read_only=True) as con:
        con.register("ids", pd.DataFrame({"source_id": list(source_ids)}))
        return con.sql("""select distinct source_id, domain, prompt from raid
                          where model = 'chatgpt' and source_id in (select source_id from ids)""").df()


def order(df, seed=0):
    """ train and test source_ids in a fixed shuffled order, so a bigger n only adds new prompts. No recipes """
    ids = [s.drop_duplicates("source_id").sample(frac=1, random_state=seed) for s in model.build_data_split(df)]
    return [s.loc[s["domain"] != "recipes", "source_id"] for s in ids]   # recipe format is a shortcut, filter after the shuffle so the order holds


def generate(client, name, prompt) -> dict:
    """ one completion with its token usage """
    model_id, effort, _ = MODELS[name]
    r = client.responses.create(model=model_id, input=prompt, max_output_tokens=MAX_TOKENS,
                                **({"reasoning": {"effort": effort}} if effort else {}))
    u = r.usage
    return {"generation": r.output_text, "in": u.input_tokens, "out": u.output_tokens,
            "reasoning": getattr(u.output_tokens_details, "reasoning_tokens", 0)}


def run(n_train, n_test, names=tuple(MODELS), workers=8):
    """ generate the first n_train and n_test prompts for each model, skipping ones already saved """
    train, test = order(ingest.load())
    p = prompts(list(train[:n_train]) + list(test[:n_test]))
    OUT_DIR.mkdir(exist_ok=True)
    client = OpenAI()
    for name in names:
        path = OUT_DIR / f"{name}.csv"
        done = set(pd.read_csv(path)["source_id"]) if path.exists() else set()
        todo = p[~p["source_id"].isin(done)]
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(generate, client, name, row.prompt): row for row in todo.itertuples()}
            failed = 0
            for f in as_completed(futures):   # save each reply as it arrives so a failed run loses nothing
                row = futures[f]
                try:
                    out = f.result()
                except Exception as e:   # keep going so paid replies still in flight get saved, failures retry next run
                    failed += 1
                    print(name, row.source_id, str(e)[:120])
                    continue
                pd.DataFrame([{"source_id": row.source_id, "domain": row.domain, "model": name, **out}]).to_csv(
                    path, mode="a", header=not path.exists(), index=False)
        print(name, "new", len(todo) - failed, "failed", failed)


def summary(n_prompts=2000):
    """ tokens, length and cost per model so far, cost projected to n_prompts """
    rows = []
    for name, (model_id, _, (pin, pout)) in MODELS.items():
        path = OUT_DIR / f"{name}.csv"
        if not path.exists():
            continue
        g = pd.read_csv(path)
        words = g["generation"].fillna("").str.split().str.len()
        cost = (g["in"] * pin + g["out"] * pout) / 1e6
        rows.append({"model": model_id, "calls": len(g), "out_tok": g["out"].mean(), "reasoning": g["reasoning"].mean(),
                     "words": words.mean(), "ok_100": (words >= 100).mean(), "cost": cost.sum(),
                     f"cost_{n_prompts}": cost.mean() * n_prompts})
    s = pd.DataFrame(rows)
    print(s.round(4).to_string(index=False))
    print(f"spent ${s['cost'].sum():.4f}, projected ${s[f'cost_{n_prompts}'].sum():.2f} for {n_prompts} prompts per model")


if __name__ == "__main__":
    run(10, 10)
    summary()

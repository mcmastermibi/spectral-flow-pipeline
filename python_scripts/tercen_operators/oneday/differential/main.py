"""Entry point — implementation pending. See README for the design and expected
inputs/outputs. Once implemented, the canonical pattern is:

    from tercen.client.context import TercenContext
    ctx = TercenContext()
    df  = ctx.select()
    out = compute(df)        # imported from lib.py
    ctx.save(out)
"""

if __name__ == "__main__":
    raise NotImplementedError(
        "This operator is a placeholder. See ../cofactor_estimate/main.py for "
        "the reference implementation we'll mirror once the upstream operator "
        "(cofactor_estimate_oneday) is validated end-to-end on tercen.com."
    )

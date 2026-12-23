"""Score directional change captions."""
import argparse
import json
from pathlib import Path

import torch

from spatial_vqa.model import SatelliteVLM


@torch.no_grad()
def run(model, output, evidence):
    rows=json.loads((output/"spacenet-examples.json").read_text())
    engine=SatelliteVLM(model,threads=2)
    results = []
    caption_question = "Does the right panel contain more or fewer buildings than the left panel?"
    for row in rows:
        pair = output / row["pair"]
        reverse = pair.with_name(pair.stem + "-reversed.png")
        images = engine.vision([pair, reverse])
        options = ("more", "fewer")
        choices = engine.logits([engine.encode(caption_question, options)] * 2, [2, 2], images)
        counts = [row["first_count"], row["second_count"]]
        for image, reference, counts_order, index in zip(
            (pair, reverse), options, (counts, counts[::-1]), choices.argmax(1).tolist(), strict=True
        ):
            prediction = options[index]
            results.append({
                "site": row["site"], "image": image.name, "question": caption_question,
                "reference": reference, "prediction": prediction, "reference_counts": counts_order,
                "caption": f"The right panel shows {prediction} buildings than the left panel.",
            })

    scores = {
        "cases": len(results),
        "correct": sum(r["prediction"] == r["reference"] for r in results),
        "results": results,
    }
    (evidence / "captions.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(scores["correct"], "/", scores["cases"], "correct")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("data/model"))
    parser.add_argument("--examples",type=Path,default=Path("examples"))
    parser.add_argument("--evidence",type=Path,default=Path("evidence"))
    parser.add_argument("--spacenet",type=Path)
    args=parser.parse_args()
    args.evidence.mkdir(parents=True,exist_ok=True)
    run(args.model,args.examples,args.evidence)


if __name__=="__main__":
    main()

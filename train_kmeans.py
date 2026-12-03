"""Entrena el perfil K-Means para el escenario A o B seleccionado explícitamente."""
import argparse
from pathlib import Path

from kmeans_service import train

DATASETS = {
    "A": "Dataset_10000_Bolivia_Sintetico.csv",
    "B": "Dataset_10000_Bolivia_Sintetico_B.csv",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena K-Means con un escenario explícito.")
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    dataset = args.dataset or root / DATASETS[args.scenario]
    output = args.output_dir or root / "artifacts"
    if not dataset.exists():
        command = ("python Dataset_10000_Bolivia_Sintetico_B.py" if args.scenario == "B"
                   else "python Dataset_10000_Bolivia_Sintetico.py")
        raise SystemExit(f"No existe el dataset del escenario {args.scenario}: {dataset}. Genéralo con `{command}`.")

    result = train(dataset, output, target_k=4, scenario=args.scenario)
    print(f"K-Means escenario {args.scenario}: k={result['selected_k']}, "
          f"silhouette={result['silhouette']:.4f}, registros={result['records']}")

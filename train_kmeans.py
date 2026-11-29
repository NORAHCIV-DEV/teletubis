from pathlib import Path
from kmeans_service import train

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    dataset = root / "Dataset_10000_Bolivia_Sintetico_B.csv"
    if not dataset.exists():
        dataset = root / "Dataset_10000_Bolivia_Sintetico.csv"
    result = train(dataset, root / "artifacts", target_k=4)
    print(f"K-Means entrenado: k={result['selected_k']}, silhouette={result['silhouette']:.4f}, "
          f"registros={result['records']}")

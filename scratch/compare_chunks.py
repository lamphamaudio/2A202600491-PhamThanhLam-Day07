
import sys
from pathlib import Path
sys.path.append(str(Path.cwd()))
from src.chunking import ChunkingStrategyComparator

def main():
    comparator = ChunkingStrategyComparator()
    datav2_dir = Path("datav2")
    sample_file = next(datav2_dir.glob("*.md"))
    text = sample_file.read_text(encoding="utf-8")
    
    results = comparator.compare(text, chunk_size=500)
    print(f"Comparison for {sample_file.name}:")
    for strategy, metrics in results.items():
        print(f"{strategy}: {metrics['count']} chunks, avg length {metrics['avg_length']:.1f}")

if __name__ == "__main__":
    main()

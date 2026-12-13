"""Use the released static query table with PIRB's unchanged full-model document index."""
import hashlib
import os
from pathlib import Path
import sys


def main():
    arguments = sys.argv[1:]
    if not arguments: raise ValueError('Expected PIRB entry point and arguments')
    table = Path(os.environ['PIRB_STATIC_QUERY_MODEL']).resolve(strict=True)
    for key in ['PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF']: os.environ.pop(key, None)
    from run_pirb import main as run, configure_jvm_memory
    configure_jvm_memory()
    sys.path.insert(0, str(Path(arguments[0]).resolve().parent))
    from search.splade import SpladeEncoder, SpladeIndex
    from sentence_transformers import SparseEncoder
    # Static table stays in FP32, as exported. No CPU performance measurements.
    if (table / 'static_query.json').is_file():
        # Transfer packages can contain the raw table rather than a complete
        # ST Router export. Use the same shipped loader as the released table.
        import importlib.util
        loader_path = Path(os.environ['PIRB_STATIC_QUERY_LOADER']).resolve(strict=True)
        spec = importlib.util.spec_from_file_location('pirb_static_query_loader', loader_path)
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        query_module = loader.SparseStaticExpansion.from_table_dir(str(table))
        model = SparseEncoder(modules=[query_module], device='cpu')
    else:
        model = SparseEncoder(str(table), device='cpu', trust_remote_code=True)
    signature = hashlib.sha256()
    for path in sorted(table.rglob('*')):
        if path.is_file() and path.suffix in ['.json', '.py', '.safetensors']:
            signature.update(str(path.relative_to(table)).encode()); signature.update(path.read_bytes())
    tag = signature.hexdigest()[:16]
    original_name = SpladeIndex.name

    def name(index):
        # Separate query-result cache; document vectors and Lucene index remain shared.
        return original_name(index) + '_static_' + tag

    def encode_queries(encoder, queries, batch_size, query_ids=None):
        if model.tokenizer.get_vocab() != encoder.tokenizer.get_vocab(): raise ValueError('Static/document vocabularies differ')
        identifiers = queries if query_ids is None else query_ids
        result = {}; cached = {}
        for start in range(0, len(queries), batch_size):
            texts = queries[start:start+batch_size]
            vectors = model.encode_query(texts,batch_size=batch_size,convert_to_tensor=True,
                                         convert_to_sparse_tensor=False,show_progress_bar=False)
            if vectors.is_sparse: vectors = vectors.to_dense()
            outputs = encoder._output_to_weight_dicts(vectors.detach().float().cpu().numpy())
            result.update(zip(identifiers[start:start+batch_size],outputs)); cached.update(zip(texts,outputs))
        encoder.queries_cache = cached
        return result

    SpladeIndex.name = name
    SpladeEncoder.encode_queries = encode_queries
    if os.environ.get('PIRB_REQUIRE_EXISTING_INDEX') == '1':
        def no_rebuild(index, docs):
            raise RuntimeError('Static reuse pass requires an already complete document index; rebuilding is forbidden')
        SpladeIndex.build = no_rebuild
    print('[PIRB] Static query SHA256 prefix='+tag+'; full-model documents; normal query quantization',flush=True)
    run(arguments)


if __name__ == '__main__': main()

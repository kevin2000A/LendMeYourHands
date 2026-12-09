"""Explicit metadata-contract reader for existing raw VAE tensor-shard caches.

This opt-in path validates dataset order, visual semantics, pinned builds,
complete index coverage, shard sizes and loaded tensor headers/shapes. It does
not calculate content fingerprints or fall back to online VAE encoding.
"""
from collections import OrderedDict
import json
import logging
from pathlib import Path
from omegaconf import OmegaConf
import torch

from .binding import CacheBinding, CacheDataProjection, CacheRuntimeBindings, _sample_id
from .config import CacheMode, CacheValidationMode
from .errors import CacheError
from .fields import cache_key_for_sample, expected_vae_latent_shapes, vae_artifact_id
from .vae_latent import VaeLatentSource, output_key_mapping

logger = logging.getLogger(__name__)


def _require(ok, message):
    if not ok:
        raise CacheError(message)


def _inside(root, relative):
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()), f'Cache path escapes root: {relative}')
    return path


def _json(path):
    with path.open() as stream:
        return json.load(stream)


class MetadataArtifactReader:
    """A pinned raw artifact; tensors stay in a process-local mmap LRU."""

    def __init__(self, root, artifact_id, build_id, sample_count, shape, dtype,
                 *, max_cached_shards=8):
        self.root = Path(root).resolve()
        self.artifact_id, self.build_id = str(artifact_id), str(build_id)
        self.sample_count, self.shape, self.dtype = int(sample_count), tuple(shape), str(dtype)
        self.max_cached_shards = int(max_cached_shards)
        _require(self.max_cached_shards > 0, 'max_cached_shards must be positive')
        catalog = _json(self.root / 'catalog.json')
        _require(catalog.get('schema_version') == 3 and catalog.get('cache_type') == 'wam_artifact_cache',
                 'Unsupported VAE cache catalog')
        entry = catalog['artifacts'][self.artifact_id]
        _require(entry['build_id'] == self.build_id and entry['backend'] == 'tensor_shard_v3',
                 'Cache catalog build/backend mismatch')
        manifest_path = _inside(self.root, entry['manifest'])
        self.directory = manifest_path.parent
        self.manifest = _json(manifest_path)
        self._header(self.manifest)
        _require(self.manifest.get('complete') is True, 'Cache artifact is incomplete')
        contract = self.manifest['contract']
        _require(contract['key_codec'] == 'sample_int_v1' and contract['sample_count'] == self.sample_count,
                 'Cache keyspace/sample count mismatch')
        _require(contract['values'] == {'latent': {'shape': list(self.shape), 'dtype': self.dtype}},
                 'Cache latent shape/dtype mismatch')
        _require(self.manifest.get('value_codec', 'raw') == 'raw', 'Only raw VAE artifacts are supported')
        index = _json(_inside(self.directory, self.manifest['index_file']))
        self._header(index)
        self.entries = index['entries']
        _require(index['sample_count'] == len(self.entries) == self.sample_count,
                 'Cache index does not cover the full dataset')
        descriptors = self.manifest['shards']
        self.shards = {item['file']: item for item in descriptors}
        _require(len(self.shards) == len(descriptors) and descriptors, 'Duplicate/empty shard descriptors')
        _require(sum(item['rows'] for item in descriptors) == self.sample_count, 'Cache shard row total mismatch')
        locations = set()
        for sample_id in range(self.sample_count):
            key = cache_key_for_sample(sample_id)
            _require(key in self.entries, f'Missing cache key: {key}')
            entry = self.entries[key]
            shard, offset = entry['shard'], entry['offset']
            _require(shard in self.shards and type(offset) is int
                     and 0 <= offset < self.shards[shard]['rows'], f'Invalid cache index location: {key}')
            _require((shard, offset) not in locations, f'Duplicate cache index location: {key}')
            locations.add((shard, offset))
        for filename, descriptor in self.shards.items():
            path = _inside(self.directory / 'shards', filename)
            _require(path.stat().st_size == descriptor['bytes'], f'Cache shard size mismatch: {path}')
        self._loaded = OrderedDict()

    def _header(self, value):
        _require(value.get('schema_version') == 3 and value.get('artifact_id') == self.artifact_id
                 and value.get('build_id') == self.build_id, 'Cache schema/artifact/build mismatch')

    def get_many(self, keys):
        tensors = []
        for key in keys:
            entry = self.entries[key]
            filename, offset = entry['shard'], entry['offset']
            if filename not in self._loaded:
                path = _inside(self.directory / 'shards', filename)
                _require(path.stat().st_size == self.shards[filename]['bytes'], f'Cache shard size changed: {path}')
                payload = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
                self._header(payload)
                _require(len(payload['keys']) == self.shards[filename]['rows'], 'Cache shard row count mismatch')
                _require(set(payload['values']) == {'latent'}, 'Unexpected cache tensor fields')
                tensor = payload['values']['latent']
                _require(tuple(tensor.shape) == (len(payload['keys']), *self.shape)
                         and str(tensor.dtype).removeprefix('torch.') == self.dtype,
                         'Loaded VAE tensor shape/dtype mismatch')
                self._loaded[filename] = payload
                while len(self._loaded) > self.max_cached_shards:
                    self._loaded.popitem(last=False)
            self._loaded.move_to_end(filename)
            payload = self._loaded[filename]
            _require(payload['keys'][offset] == key, f'Cache row does not identify {key}')
            tensors.append(payload['values']['latent'][offset])
        return {'latent': torch.stack(tensors)}


class MetadataVaeBinding(CacheBinding):
    def __init__(self, specs, output_keys, projection, max_cached_shards):
        super().__init__(output_keys=output_keys, data_projection=projection,
                         max_cached_shards=max_cached_shards)
        self.specs = specs
        self._readers = {}

    @property
    def enabled(self):
        return True

    def _artifact(self, artifact_id):
        if artifact_id not in self._readers:
            self._readers[artifact_id] = MetadataArtifactReader(
                **self.specs[artifact_id], max_cached_shards=self.max_cached_shards)
        return self._readers[artifact_id]

    def enrich_batch(self, samples, collated):
        result = dict(collated)
        keys = [cache_key_for_sample(_sample_id(sample[self.sample_id_key])) for sample in samples]
        for artifact_id in self.specs:
            values = self._artifact(artifact_id).get_many(keys)
            result[self.output_keys[artifact_id]['latent']] = values['latent']
        return result

    def enrich_item(self, sample):
        result = dict(sample)
        key = cache_key_for_sample(_sample_id(sample[self.sample_id_key]))
        for artifact_id in self.specs:
            result[self.output_keys[artifact_id]['latent']] = self._artifact(artifact_id).get_many([key])['latent'][0]
        return result

    def contiguous_shard_sample_ranges(self, artifact_id='vae_latent.current'):
        raise CacheError('Explicit metadata reuse preserves the native sampler; cache locality sampling is unsupported')

    def close(self):
        self._readers.clear()

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_readers'] = {}
        return state


class MetadataVaeCacheManager:
    def __init__(self, config, cfg):
        self.config, self.raw_config = config, cfg
        self.mode = config.mode
        binding = cfg.data.video_latent_cache.metadata_binding
        self.binding = OmegaConf.to_container(binding, resolve=True) if OmegaConf.is_config(binding) else dict(binding)
        _require(config.mode is CacheMode.READ and config.validation_mode is CacheValidationMode.META_ONLY
                 and not config.vlm_enabled and config.vae_value_codec == 'raw',
                 'Explicit metadata binding requires read/meta-only/raw VAE cache, without VLM cache')

    def prepare_training(self, *, model, datasets, distributed, profiler=None):
        from .manager import _broadcast_payload, _is_main_process, _select_training_data_projection

        dataset = datasets['train']
        payload = [None]
        if _is_main_process():
            try:
                specs = self._validate(model, dataset)
                payload[0] = {'ok': True, 'specs': specs}
            except Exception as error:
                payload[0] = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
        _broadcast_payload(payload)
        _require(payload[0]['ok'], f"Metadata VAE cache rejected: {payload[0].get('error')}")
        specs = payload[0]['specs']
        projection = _select_training_data_projection(fields=self.config.fields, model=model, dataset=dataset)
        _require(projection is not CacheDataProjection.DEFAULT,
                 'Metadata VAE cache requires a supported source-image projection')
        binding = MetadataVaeBinding(specs, output_key_mapping(self.config.fields),
                                     projection, self.config.max_cached_shards)
        logger.info('Explicit metadata VAE cache PASS: root=%s build=%s samples=%d projection=%s; no online fallback',
                    self.config.root, self.binding['build_id'], len(dataset), projection.value)
        return CacheRuntimeBindings({'train': binding, 'validation': CacheBinding()})

    def _validate(self, model, dataset):
        source = VaeLatentSource.create(dataset, self.config.fields)
        metadata = self.binding
        producer, binding = metadata['producer'], metadata['dataset_binding']
        actual_datasets = [dict(root=str(item.root.resolve()), frames=len(item),
                                episodes=item.num_episodes, fps=item.fps)
                           for item in dataset.lerobot_dataset.multi_dataset._datasets]
        expected_datasets = [{**item, 'root': str(Path(item['root']).resolve())} for item in binding['datasets']]
        _require(actual_datasets == expected_datasets, 'Cache dataset identity/order mismatch')
        layout = 'joint' if dataset.single_canvas else 'per_view_vertical'
        _require(dataset.concat_multi_camera == 'vertical', 'Metadata reuse currently requires vertical cameras')
        actual = dict(num_frames=dataset.num_frames, action_video_freq_ratio=dataset.action_video_freq_ratio,
                      video_size=list(dataset.video_size), concat_multi_camera=dataset.concat_multi_camera,
                      recent_frame_offset=dataset.memory_recent_frame_offset, vae_encode_layout=layout)
        _require(all(binding.get(key) == value for key, value in actual.items()), 'Cache visual binding mismatch')
        _require(dataset.lerobot_dataset.global_sample_stride == 1, 'Cache requires global_sample_stride=1')
        _require(len(dataset) == sum(item['frames'] for item in actual_datasets), 'Cache requires the complete dataset keyspace')
        _require(producer['vae_encode_layout'] == layout and producer['camera_order'] == dataset.video_view_names
                 and producer['view_count'] == len(dataset.video_view_names), 'Cache camera/layout mismatch')
        vae_path = Path(self.raw_config.model.model_id) / 'Wan2.2_VAE.pth'
        _require(vae_path.resolve() == Path(producer['model_path']).resolve(), 'Cache VAE model path mismatch')
        _require(producer['input_dtype'] == producer['output_dtype'] == str(model.torch_dtype).removeprefix('torch.'),
                 'Cache producer dtype mismatch')
        if layout == 'joint':
            reference = OmegaConf.load(metadata['reference_config'])
            ref = reference.data.train
            _require(Path(ref.cache_root).resolve() == self.config.root.resolve()
                     and str(ref.cache_build_id) == metadata['build_id']
                     and reference.model.vae_encode_layout == 'joint', 'Joint cache provenance mismatch')
            reference_binding = OmegaConf.to_container(ref.cache_binding, resolve=True)
            reference_binding['vae_encode_layout'] = 'joint'
            _require(reference_binding == binding, 'Joint reference dataset/visual binding mismatch')
            reference_images = OmegaConf.to_container(ref.shape_meta.images, resolve=True)
            runtime_images = dataset.shape_meta['images']
            # Dataset construction adds derived lerobot_key fields to the saved image specs.
            _require(len(reference_images) == len(runtime_images)
                     and all(all(actual.get(key) == value for key, value in expected.items())
                             for expected, actual in zip(reference_images, runtime_images)),
                     'Joint reference image preprocessing mismatch')
        shapes = expected_vae_latent_shapes(model.vae, video_size=dataset.video_size,
                                            current_video_frames=len(dataset.video_sample_indices),
                                            video_layout=source.layout, num_views=len(dataset.video_view_names),
                                            fields=self.config.fields)
        specs = {}
        for field in self.config.fields:
            artifact_id = vae_artifact_id(field)
            spec = dict(root=str(self.config.root), artifact_id=artifact_id, build_id=metadata['build_id'],
                        sample_count=len(dataset), shape=list(shapes[field]), dtype=producer['output_dtype'])
            reader = MetadataArtifactReader(**spec, max_cached_shards=self.config.max_cached_shards)
            if layout != 'joint':
                _require(reader.manifest.get('producer') == producer
                         and reader.manifest.get('dataset_binding') == binding,
                         'Per-view producer or dataset binding mismatch')
            # Sample both ends of each source dataset, checking real shard rows as well as the index.
            cursor, probes = 0, []
            for item in actual_datasets:
                probes.extend([cursor, cursor + item['frames'] - 1])
                cursor += item['frames']
            reader.get_many([cache_key_for_sample(i) for i in probes])
            specs[artifact_id] = spec
        return specs

# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
from collections import defaultdict

from jinja2 import Environment, FileSystemLoader

from xinference._model_catalog import load_model_catalog


# Mock engine libraries before importing xinference modules
def mock_engine_libraries():
    """Mock engine libraries to make them appear installed for documentation generation"""
    from types import ModuleType
    from importlib.machinery import ModuleSpec

    # Create mock vllm module
    vllm_mock = ModuleType('vllm')
    vllm_mock.__version__ = "1.0.0"  # Latest version for full feature support
    vllm_mock.__spec__ = ModuleSpec('vllm', None)
    vllm_mock.__file__ = "mock_vllm.py"

    # Create mock mlx module with core submodule

    mlx_mock = ModuleType('mlx')
    mlx_mock.__version__ = "1.0.0"
    mlx_mock.__spec__ = ModuleSpec('mlx', None)
    mlx_mock.__file__ = "mock_mlx.py"

    mlx_core_mock = ModuleType('mlx.core')
    mlx_core_mock.__spec__ = ModuleSpec('mlx.core', None)
    mlx_core_mock.__file__ = "mock_mlx_core.py"
    # Add required attributes for xoscar serialization
    mlx_core_mock.array = type('MockArray', (), {})
    mlx_mock.core = mlx_core_mock

    # Create mock sglang module
    sglang_mock = ModuleType('sglang')
    sglang_mock.__version__ = "1.0.0"  # Latest version for full feature support
    sglang_mock.__spec__ = ModuleSpec('sglang', None)
    sglang_mock.__file__ = "mock_sglang.py"

    # Create mock xllamacpp module with proper module spec for importlib.util.find_spec
    import importlib.machinery

    xllamacpp_mock = ModuleType('xllamacpp')
    xllamacpp_mock.__version__ = "1.0.0"

    # Create a proper ModuleSpec that importlib.util.find_spec can find
    xllamacpp_spec = importlib.machinery.ModuleSpec('xllamacpp', None)
    xllamacpp_spec.origin = "mock_xllamacpp.py"
    xllamacpp_mock.__spec__ = xllamacpp_spec
    xllamacpp_mock.__file__ = "mock_xllamacpp.py"

    # Create mock mlx_lm module
    mlx_lm_mock = ModuleType('mlx_lm')
    mlx_lm_mock.__version__ = "1.0.0"
    mlx_lm_mock.__spec__ = ModuleSpec('mlx_lm', None)
    mlx_lm_mock.__file__ = "mock_mlx_lm.py"

    # Create mock mlx_vlm module
    mlx_vlm_mock = ModuleType('mlx_vlm')
    mlx_vlm_mock.__version__ = "1.0.0"
    mlx_vlm_mock.__spec__ = ModuleSpec('mlx_vlm', None)
    mlx_vlm_mock.__file__ = "mock_mlx_vlm.py"

    # Mock these modules in sys.modules
    sys.modules['vllm'] = vllm_mock
    sys.modules['mlx'] = mlx_mock
    sys.modules['mlx.core'] = mlx_core_mock
    sys.modules['sglang'] = sglang_mock
    sys.modules['xllamacpp'] = xllamacpp_mock
    sys.modules['mlx_lm'] = mlx_lm_mock
    sys.modules['mlx_vlm'] = mlx_vlm_mock


# Apply mocking before importing xinference modules
mock_engine_libraries()


# Mock platform checks BEFORE importing xinference modules
def mock_platform_checks():
    """Mock platform and hardware checks for documentation generation"""
    # Import and mock engine checks without modifying system-wide platform settings
    try:
        from xinference.model.llm.omni.core import OmniModel
        OmniModel._supported_runtime = staticmethod(lambda: True)
        OmniModel.check_lib = classmethod(lambda cls: True)

        # Mock vLLM platform checks
        import xinference.model.llm.vllm.core as vllm_core
        vllm_core.VLLMModel._is_linux = lambda: True
        vllm_core.VLLMModel._has_cuda_device = lambda: True
        vllm_core.VLLMChatModel._is_linux = lambda: True
        vllm_core.VLLMChatModel._has_cuda_device = lambda: True
        vllm_core.VLLMMultiModel._is_linux = lambda: True
        vllm_core.VLLMMultiModel._has_cuda_device = lambda: True
        vllm_core._qwen4_runtime_error = lambda: None
        vllm_core._glm54_runtime_error = lambda: None
        vllm_core.muse_python_error = lambda family: None
        vllm_core._minicpm5_moe_vllm_error = lambda *args, **kwargs: None

        try:
            from xinference.model.llm.transformers.multimodal import glm_loop
            glm_loop._glm54_runtime_error = lambda: None
        except ImportError:
            pass

        # Mock SGLang platform checks if available
        try:
            import xinference.model.llm.sglang.core as sglang_core
            sglang_core.SGLANGModel._is_linux = lambda: True
            sglang_core.SGLANGModel._has_cuda_device = lambda: True
            sglang_core.SGLANGChatModel._is_linux = lambda: True
            sglang_core.SGLANGChatModel._has_cuda_device = lambda: True
            sglang_core.SGLANGVisionModel._is_linux = lambda: True
            sglang_core.SGLANGVisionModel._has_cuda_device = lambda: True
            sglang_core._qwen4_runtime_error = lambda: None
            sglang_core._glm54_runtime_error = lambda: None
            sglang_core.muse_python_error = lambda family: None
            sglang_core._minicpm5_moe_runtime_error = lambda **kwargs: None
        except ImportError:
            pass

        # Mock MLX engine platform checks by monkey-patching the imports within MLX module
        try:
            # First, let's monkey-patch sys and platform imports within the MLX module only
            import xinference.model.llm.mlx.core as mlx_core
            from xinference.model.llm.mlx.amphionlive import AmphionLiveModel

            AmphionLiveModel._is_darwin_and_apple_silicon = staticmethod(lambda: True)

            # Create mock objects that look like sys.platform and platform functions
            class MockSys:
                platform = "darwin"

            class MockPlatform:
                @staticmethod
                def system():
                    return "Darwin"

                @staticmethod
                def processor():
                    return "arm"

            # Store original references
            original_mlx_match = mlx_core.MLXModel.match_json
            original_mlx_chat_match = mlx_core.MLXChatModel.match_json
            original_mlx_vision_match = mlx_core.MLXVisionModel.match_json

            # Now create wrapper functions that replace sys and platform only during the platform check
            def create_wrapped_match_json(original_match):
                def wrapped_match_json(cls, llm_family, llm_spec, quantization):
                    # Temporarily replace sys and platform in the MLX module
                    import sys as original_sys
                    import platform as original_platform

                    # Replace sys and platform temporarily
                    mlx_core.sys = MockSys()
                    mlx_core.platform = MockPlatform()

                    try:
                        # Call the original match_json which will now see the mocked platform
                        result = original_match.__func__(cls, llm_family, llm_spec, quantization)
                        return result
                    finally:
                        # Restore original sys and platform
                        mlx_core.sys = original_sys
                        mlx_core.platform = original_platform

                return classmethod(wrapped_match_json)

            # Apply the wrapped match_json methods
            mlx_core.MLXModel.match_json = create_wrapped_match_json(original_mlx_match)
            mlx_core.MLXChatModel.match_json = create_wrapped_match_json(original_mlx_chat_match)
            mlx_core.MLXVisionModel.match_json = create_wrapped_match_json(original_mlx_vision_match)

        except ImportError:
            pass

    except Exception as e:
        # If any mocking fails, continue without it
        print(f"Warning: Could not mock some engine platform checks: {e}")
        pass


mock_platform_checks()

from xinference.model.llm.llm_family import SUPPORTED_ENGINES, check_engine_by_spec_parameters
from xinference.model.llm.vllm.core import VLLM_INSTALLED, VLLM_SUPPORTED_MODELS, VLLM_SUPPORTED_CHAT_MODELS

# Mock platform checks again after imports to ensure they stick

# Re-register engines with mocked platform checks
from xinference.model.llm import generate_engine_config_by_model_family
from xinference.model.llm.llm_family import BUILTIN_LLM_FAMILIES, LLM_ENGINES

# Clear existing engine configurations
LLM_ENGINES.clear()

# Re-register all model families with mocked platform checks
for family in BUILTIN_LLM_FAMILIES:
    generate_engine_config_by_model_family(family)

MODEL_HUB_HUGGING_FACE = "Hugging Face"
MODEL_HUB_MODELSCOPE = "ModelScope"
_LEGACY_TRANSFORMERS_FORMATS = {"pytorch", "gptq", "awq", "bnb"}


def build_architecture_to_models(models):
    architecture_to_models = defaultdict(list)
    for model in models:
        for architecture in model.get("architectures", []) or []:
            architecture_to_models[architecture].append(model["model_name"])
    return architecture_to_models


def get_metrics_from_url(metrics_url):
    from prometheus_client.parser import text_string_to_metric_families
    import requests

    metrics = requests.get(metrics_url).content.decode("utf-8")
    # The parser names a counter family without its "_total" suffix, but the
    # exported series, and so the name to query, keep it.
    exported_counters = {
        fields[2]
        for fields in (line.split() for line in metrics.splitlines())
        if fields[:2] == ["#", "TYPE"] and fields[3:4] == ["counter"]
    }
    result = []
    for family in text_string_to_metric_families(metrics):
        name = family.name
        if family.type == "counter" and f"{name}_total" in exported_counters:
            name = f"{name}_total"
        result.append({
            "name": name,
            "type": family.type,
            "help": family.documentation,
        })
    return result


def _can_use_transformers_legacy(model, model_spec):
    # The generic causal-LM loader cannot serve these multimodal architectures.
    if {
        "GlmLoopForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "MuseSparkForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    }.intersection(model.get("architectures", [])):
        return False
    if model_spec.get("model_format") not in _LEGACY_TRANSFORMERS_FORMATS:
        return False
    abilities = set(model.get("model_ability", []))
    return "chat" in abilities or "generate" in abilities


def _extract_primary_model_src(model):
    if model.get("model_specs"):
        for spec in model["model_specs"]:
            if isinstance(spec, dict) and "model_src" in spec:
                return spec["model_src"]
    return model.get("model_src")


def generate_three_d_docs(env):
    catalog = '../../xinference/model/three_d/models'
    models = sorted(
        load_model_catalog(catalog) if os.path.lexists(catalog) else [],
        key=lambda model: model['model_name'].casefold(),
    )
    output_dir = './models/builtin/3d'
    os.makedirs(output_dir, exist_ok=True)
    template = env.get_template('3d.rst.jinja')
    generated = set()
    for model in models:
        filename = f"{model['model_name'].lower()}.rst"
        rendered = template.render(model)
        with open(os.path.join(output_dir, filename), 'w', encoding='utf-8') as file:
            file.write(rendered + '\n')
        generated.add(filename)

    for filename in os.listdir(output_dir):
        if filename.endswith('.rst') and filename != 'index.rst' and filename not in generated:
            os.remove(os.path.join(output_dir, filename))

    rendered = env.get_template('3d_index.rst.jinja').render(models=models)
    with open(os.path.join(output_dir, 'index.rst'), 'w', encoding='utf-8') as file:
        file.write(rendered)


def main():
    template_dir = '../templates'
    env = Environment(loader=FileSystemLoader(template_dir))

    models = load_model_catalog('../../xinference/model/llm/models')

    model_by_names = {m['model_name']: m for m in models}

    sorted_models = []
    output_dir = './models/builtin/llm'
    os.makedirs(output_dir, exist_ok=True)
    current_files = {f for f in os.listdir(output_dir) if os.path.isfile(os.path.join(output_dir, f))}

    for model_name in sorted(model_by_names, key=str.lower):

        model = model_by_names[model_name]
        sorted_models.append(model)

        for model_spec in model['model_specs']:
            model_spec['model_hubs'] = []
            quantizations = model_spec.get('quantizations', [])

            # Process different model sources
            if 'model_src' in model_spec:
                # Handle new model_src structure
                if 'huggingface' in model_spec['model_src']:
                    hf_src = model_spec['model_src']['huggingface']
                    model_spec['model_hubs'].append({
                        'name': MODEL_HUB_HUGGING_FACE,
                        'url': f"https://huggingface.co/{hf_src['model_id']}"
                    })
                    # Set model_id and quantizations for template compatibility
                    model_spec['model_id'] = hf_src['model_id']
                    model_spec['quantizations'] = hf_src['quantizations']
                    quantizations = hf_src['quantizations']

                if 'modelscope' in model_spec['model_src']:
                    ms_src = model_spec['model_src']['modelscope']
                    model_spec['model_hubs'].append({
                        'name': MODEL_HUB_MODELSCOPE,
                        'url': f"https://modelscope.cn/models/{ms_src['model_id']}"
                    })

                # If only modelscope exists and no huggingface, use modelscope data
                if 'modelscope' in model_spec['model_src'] and 'huggingface' not in model_spec['model_src']:
                    ms_src = model_spec['model_src']['modelscope']
                    model_spec['model_id'] = ms_src['model_id']
                    model_spec['quantizations'] = ms_src['quantizations']
                    quantizations = ms_src['quantizations']

                if 'local' in model_spec['model_src']:
                    local_src = model_spec['model_src']['local']
                    model_spec['strata_profile'] = local_src['strata_profile']
                    model_spec['quantizations'] = local_src['quantizations']
                    quantizations = local_src['quantizations']
            else:
                # Fallback for old format if still exists
                model_spec['model_hubs'].append({
                    'name': MODEL_HUB_HUGGING_FACE,
                    'url': f"https://huggingface.co/{model_spec['model_id']}"
                })
                quantizations = model_spec.get('quantizations', [])

            # model engines
            engines = []
            for engine in SUPPORTED_ENGINES:
                for quantization in quantizations:
                    size = model_spec['model_size_in_billions']
                    if isinstance(size, str) and '_' not in size:
                        size = int(size)
                    try:
                        check_engine_by_spec_parameters(engine, model_name, model_spec['model_format'],
                                                        size, quantization)
                    except ValueError:
                        if engine == "Transformers" and _can_use_transformers_legacy(
                            model, model_spec
                        ):
                            engines.append(engine)
                        continue
                    else:
                        engines.append(engine)
            model_spec['engines'] = sorted(list(set(engines)), reverse=True)

        rendered = env.get_template('llm.rst.jinja').render(model)
        output_file_name = f"{model['model_name'].lower()}.rst"
        if output_file_name in current_files:
            current_files.remove(output_file_name)
        output_file_path = os.path.join(output_dir, output_file_name)
        with open(output_file_path, 'w') as output_file:
            output_file.write(rendered)
            print(output_file_path)

    if current_files:
        for f in current_files:
            print(f"remove {f}")
            os.remove(os.path.join(output_dir, f))

    index_file_path = os.path.join(output_dir, "index.rst")
    with open(index_file_path, "w") as file:
        rendered_index = env.get_template('llm_index.rst.jinja').render(models=sorted_models)
        file.write(rendered_index)
    llm_sorted_models = sorted_models

    models = load_model_catalog('../../xinference/model/embedding/models')

    model_by_names = {m['model_name']: m for m in models}

    sorted_models = []
    output_dir = './models/builtin/embedding'
    os.makedirs(output_dir, exist_ok=True)

    for model_name in sorted(model_by_names, key=str.lower):
        model = model_by_names[model_name]

        sorted_models.append(model)

        model['model_hubs'] = []

        # Process model specs for new model_src structure
        if 'model_specs' in model and model['model_specs']:
            model_spec = model['model_specs'][0]  # Use first spec for model hubs
            if 'model_src' in model_spec:
                if 'huggingface' in model_spec['model_src']:
                    hf_src = model_spec['model_src']['huggingface']
                    model['model_hubs'].append({
                        'name': MODEL_HUB_HUGGING_FACE,
                        'url': f"https://huggingface.co/{hf_src['model_id']}"
                    })
                    # Set model_id for template compatibility (prefer huggingface)
                    model['model_id'] = hf_src['model_id']

                if 'modelscope' in model_spec['model_src']:
                    ms_src = model_spec['model_src']['modelscope']
                    model['model_hubs'].append({
                        'name': MODEL_HUB_MODELSCOPE,
                        'url': f"https://modelscope.cn/models/{ms_src['model_id']}"
                    })
                    # Only set modelscope model_id if no huggingface exists
                    if 'huggingface' not in model_spec['model_src']:
                        model['model_id'] = ms_src['model_id']
            else:
                # Fallback for old format
                model_id = model_spec.get('model_id', model.get('model_id', ''))
                model['model_id'] = model_id
                model['model_hubs'].append({
                    'name': MODEL_HUB_HUGGING_FACE,
                    'url': f"https://huggingface.co/{model_id}"
                })
        else:
            # Fallback for very old format
            if 'model_id' in model:
                model['model_hubs'].append({
                    'name': MODEL_HUB_HUGGING_FACE,
                    'url': f"https://huggingface.co/{model['model_id']}"
                })

        rendered = env.get_template('embedding.rst.jinja').render(model)
        output_file_path = os.path.join(output_dir, f"{model['model_name'].lower()}.rst")
        with open(output_file_path, 'w') as output_file:
            output_file.write(rendered)
            print(output_file_path)

    index_file_path = os.path.join(output_dir, "index.rst")
    with open(index_file_path, "w") as file:
        rendered_index = env.get_template('embedding_index.rst.jinja').render(models=sorted_models)
        file.write(rendered_index)

    models = load_model_catalog('../../xinference/model/rerank/models')

    sorted_models = sorted(models, key=lambda x: x['model_name'].lower())
    output_dir = './models/builtin/rerank'
    os.makedirs(output_dir, exist_ok=True)

    for model in sorted_models:
        # Initialize model_hubs list
        model['model_hubs'] = []

        # Process model specs for new model_src structure
        model_spec = model['model_specs'][0]  # Use first spec for model hubs
        if 'model_src' in model_spec:
            if 'huggingface' in model_spec['model_src']:
                hf_src = model_spec['model_src']['huggingface']
                model['model_hubs'].append({
                    'name': MODEL_HUB_HUGGING_FACE,
                    'url': f"https://huggingface.co/{hf_src['model_id']}"
                })
                # Set model_id for template compatibility (prefer huggingface)
                model['model_id'] = hf_src['model_id']

            if 'modelscope' in model_spec['model_src']:
                ms_src = model_spec['model_src']['modelscope']
                model['model_hubs'].append({
                    'name': MODEL_HUB_MODELSCOPE,
                    'url': f"https://modelscope.cn/models/{ms_src['model_id']}"
                })
                # Only set modelscope model_id if no huggingface exists
                if 'huggingface' not in model_spec['model_src']:
                    model['model_id'] = ms_src['model_id']

        rendered = env.get_template('rerank.rst.jinja').render(model)
        output_file_path = os.path.join(output_dir, f"{model['model_name'].lower()}.rst")
        with open(output_file_path, 'w') as output_file:
            output_file.write(rendered)

    index_file_path = os.path.join(output_dir, "index.rst")
    with open(index_file_path, "w") as file:
        rendered_index = env.get_template('rerank_index.rst.jinja').render(models=sorted_models)
        file.write(rendered_index)

    models = load_model_catalog('../../xinference/model/image/models')

    sorted_models = sorted(models, key=lambda x: x['model_name'].lower())
    output_dir = './models/builtin/image'
    os.makedirs(output_dir, exist_ok=True)

    for model in sorted_models:
        # Process model_src for template compatibility
        model_src = _extract_primary_model_src(model)
        if model_src:
            if 'huggingface' in model_src:
                hf_src = model_src['huggingface']
                model['model_id'] = hf_src['model_id']
                # Handle GGUF related fields
                if 'gguf_model_id' in hf_src:
                    model['gguf_model_id'] = hf_src['gguf_model_id']
                if 'gguf_quantizations' in hf_src:
                    model['gguf_quantizations'] = ", ".join(hf_src['gguf_quantizations'])
                # Handle Lightning related fields
                if 'lightning_model_id' in hf_src:
                    model['lightning_model_id'] = hf_src['lightning_model_id']
                if 'lightning_versions' in hf_src:
                    model['lightning_versions'] = ", ".join(hf_src['lightning_versions'])
            elif 'modelscope' in model_src:
                model['model_id'] = model_src['modelscope']['model_id']

        available_controlnet = [cn["model_name"] for cn in model.get("controlnet", [])]
        if not available_controlnet:
            available_controlnet = None
        model["available_controlnet"] = available_controlnet
        model["model_ability"] = ', '.join(model.get("model_ability"))
        if model.get("model_family") == "sensenova_u1" and model_src:
            model["checkpoint_quantizations"] = model_src.get("huggingface", {}).get(
                "quantizations"
            )

        # Ensure gguf_quantizations is properly formatted (fallback for old format)
        if "gguf_quantizations" not in model:
            model["gguf_quantizations"] = ", ".join(model.get("gguf_quantizations", []))

        rendered = env.get_template('image.rst.jinja').render(model)
        output_file_path = os.path.join(output_dir, f"{model['model_name'].lower()}.rst")
        with open(output_file_path, 'w') as output_file:
            output_file.write(rendered)

    index_file_path = os.path.join(output_dir, "index.rst")
    with open(index_file_path, "w") as file:
        rendered_index = env.get_template('image_index.rst.jinja').render(models=sorted_models)
        file.write(rendered_index)

    from xinference.model.audio import iter_audio_engine_specs

    models = load_model_catalog('../../xinference/model/audio/models')

    models_by_name = {}
    for model in iter_audio_engine_specs(models):
        model_name = model['model_name']
        rendered_model = models_by_name.setdefault(
            model_name, {**model, 'engine_specs': []}
        )

        model_src = _extract_primary_model_src(model) or {}
        source = model_src.get('huggingface') or model_src.get('modelscope') or {}
        rendered_model['engine_specs'].extend(
            {
                'engine': model.get('engine'),
                'quantization': quantization,
                'model_id': source.get('model_id'),
            }
            for quantization in source.get('quantizations', [model.get('quantization')])
        )

    sorted_models = sorted(models_by_name.values(), key=lambda x: x['model_name'].lower())
    output_dir = './models/builtin/audio'
    os.makedirs(output_dir, exist_ok=True)
    generated_files = set()

    for model in sorted_models:
        engine_specs = model['engine_specs']
        engines = list(dict.fromkeys(spec['engine'] for spec in engine_specs))
        model['launch_note'] = None
        if len(engines) > 1 and any(spec['quantization'] is not None for spec in engine_specs):
            model['specifications'] = '\n'.join(
                f"- **{spec['engine']} ({spec['quantization'] or 'none'}) model ID:** {spec['model_id']}"
                for spec in engine_specs
            )
            model['launch_engine'] = engines[0]
            model['available_engines_section'] = (
                '\n\nAvailable engines\n'
                '^^^^^^^^^^^^^^^^^\n\n'
                + '\n'.join(f"* ``{engine}``" for engine in engines)
                + '\n\nAvailable quantizations by engine\n'
                '^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n\n'
                + '\n'.join(
                    f"* ``{engine}``: " + ', '.join(
                        f"``{spec['quantization'] or 'none'}``"
                        for spec in engine_specs if spec['engine'] == engine
                    ) for engine in engines
                )
            )
        elif any(spec['quantization'] is not None for spec in engine_specs):
            model['specifications'] = '\n'.join(
                f"- **{spec['quantization'] or 'none'} model ID:** {spec['model_id']}"
                for spec in engine_specs
            )
            model['launch_engine'] = None
            model['available_engines_section'] = (
                '\n\nAvailable quantizations\n'
                '^^^^^^^^^^^^^^^^^^^^^^^\n\n'
                + '\n'.join(
                    f"* ``{spec['quantization'] or 'none'}``"
                    for spec in engine_specs
                )
            )
        elif len(engine_specs) > 1:
            model['specifications'] = '\n'.join(
                f"- **{spec['engine']} model ID:** {spec['model_id']}"
                for spec in engine_specs
            )
            model['launch_engine'] = engine_specs[0]['engine']
            model['available_engines_section'] = (
                '\n\nAvailable engines\n'
                '^^^^^^^^^^^^^^^^^\n\n'
                + '\n'.join(
                    f"* ``{spec['engine']}``" for spec in engine_specs
                )
            )
        elif engines == ['vLLM']:
            model['specifications'] = (
                f"- **Model ID:** {engine_specs[0]['model_id']}"
            )
            model['launch_engine'] = 'vLLM'
            model['launch_note'] = (
                'Requires Linux with an NVIDIA CUDA GPU (uses the ``vLLM`` engine).'
            )
            model['available_engines_section'] = ''
        else:
            model['specifications'] = (
                f"- **Model ID:** {engine_specs[0]['model_id']}"
            )
            model['launch_engine'] = None
            model['available_engines_section'] = ''

        if model['model_family'] == 'cohere_asr_v2' and 'vLLM' in engines:
            model['launch_note'] = (
                'Use ``--model-engine vLLM`` on Linux with an NVIDIA GPU and '
                '``vllm[audio]==0.36.0``. For word timestamps, Xinference aligns the '
                'vLLM transcript on CPU using the same weights and the Transformers '
                'processor from the selected hub.'
            )

        if model['model_family'] == 'groovamusic':
            model['launch_note'] = (
                'For non-commercial academic research only. '
                'See :ref:`GroovaMusic license and usage <groovamusic_speech>`.'
            )

        rendered = env.get_template('audio.rst.jinja').render(model)
        output_file_path = os.path.join(output_dir, f"{model['model_name'].lower()}.rst")
        with open(output_file_path, 'w') as output_file:
            output_file.write(rendered.rstrip('\n'))
        generated_files.add(os.path.basename(output_file_path))

    for filename in os.listdir(output_dir):
        if filename.endswith('.rst') and filename not in generated_files and filename != 'index.rst':
            os.remove(os.path.join(output_dir, filename))

    index_file_path = os.path.join(output_dir, "index.rst")
    with open(index_file_path, "w") as file:
        rendered_index = env.get_template('audio_index.rst.jinja').render(models=sorted_models)
        file.write(rendered_index)

    models = load_model_catalog('../../xinference/model/video/models')

    models_by_name = {}
    for model in models:
        model_name = model['model_name']
        rendered_model = models_by_name.setdefault(
            model_name, {**model, 'engine_specs': []}
        )

        model_src = _extract_primary_model_src(model)
        model_id = None
        if model_src:
            primary_src = model_src.get('huggingface') or model_src.get('modelscope')
            if primary_src:
                model_id = primary_src['model_id']
                if primary_src.get('lightning_model_id'):
                    rendered_model['lightning_model_id'] = primary_src['lightning_model_id']
        rendered_model['engine_specs'].append(
            {'engine': model.get('engine'), 'model_id': model_id}
        )

    sorted_models = sorted(models_by_name.values(), key=lambda x: x['model_name'].lower())
    output_dir = './models/builtin/video'
    os.makedirs(output_dir, exist_ok=True)
    generated_files = set()

    for model in sorted_models:
        engine_specs = model['engine_specs']
        if len(engine_specs) > 1:
            model['specifications'] = '\n'.join(
                f"- **{spec['engine']} model ID:** {spec['model_id']}"
                for spec in engine_specs
            )
            model['launch_engine'] = engine_specs[0]['engine']
            model['available_engines_section'] = (
                '\n\nAvailable engines\n'
                '^^^^^^^^^^^^^^^^^\n\n'
                + '\n'.join(
                    f"* ``{spec['engine']}``" for spec in engine_specs
                )
            )
        else:
            model['specifications'] = (
                f"- **Model ID:** {engine_specs[0]['model_id']}"
            )
            model['launch_engine'] = None
            model['available_engines_section'] = ''

        if model.get('lightning_versions'):
            model['lightning_versions'] = ", ".join(model['lightning_versions'])
        model["model_ability"] = ', '.join(model.get("model_ability"))
        rendered = env.get_template('video.rst.jinja').render(model)
        output_file_path = os.path.join(output_dir, f"{model['model_name'].lower()}.rst")
        with open(output_file_path, 'w') as output_file:
            output_file.write(rendered.rstrip('\n'))
        generated_files.add(os.path.basename(output_file_path))

    for filename in os.listdir(output_dir):
        if filename.endswith('.rst') and filename not in generated_files and filename != 'index.rst':
            os.remove(os.path.join(output_dir, filename))

    index_file_path = os.path.join(output_dir, "index.rst")
    with open(index_file_path, "w") as file:
        rendered_index = env.get_template('video_index.rst.jinja').render(models=sorted_models)
        file.write(rendered_index)

    generate_three_d_docs(env)

    decision_models = load_model_catalog('../../xinference/model/decision/models')
    decision_dir = './models/builtin/decision'
    os.makedirs(decision_dir, exist_ok=True)
    decision_template = env.get_template('decision.rst.jinja')
    for model in decision_models:
        with open(os.path.join(decision_dir, f"{model['model_name']}.rst"), 'w', encoding='utf-8') as file:
            file.write(decision_template.render(model).rstrip() + '\n')
    with open(os.path.join(decision_dir, 'index.rst'), 'w', encoding='utf-8') as file:
        file.write(env.get_template('decision_index.rst.jinja').render(models=decision_models).rstrip() + '\n')

    if VLLM_INSTALLED:
        architecture_to_models = build_architecture_to_models(llm_sorted_models)
        supported_architectures = []
        for architecture in VLLM_SUPPORTED_MODELS + VLLM_SUPPORTED_CHAT_MODELS:
            if architecture not in supported_architectures:
                supported_architectures.append(architecture)
        groups = []
        for architecture in supported_architectures:
            if architecture in architecture_to_models:
                model_names = sorted(set(architecture_to_models[architecture]), key=str.lower)
                groups.append(model_names)
            else:
                groups.append([architecture])
        groups = [', '.join("``%s``" % m for m in group) for group in groups]
        vllm_model_str = '\n'.join('- %s' % group for group in groups)
        for fn in ['getting_started/installation.rst', 'user_guide/backends.rst']:
            with open(fn) as f:
                content = f.read()
            start_label = '.. vllm_start'
            end_label = '.. vllm_end'
            start = content.find(start_label) + len(start_label)
            end = content.find(end_label)
            new_content = (
                content[:start] + '\n\n' + vllm_model_str + '\n\n' + content[end:]
            )
            with open(fn, 'w') as f:
                f.write(new_content)

    try:
        output_dir = './user_guide'
        os.makedirs(output_dir, exist_ok=True)

        supervisor_metrics = get_metrics_from_url("http://127.0.0.1:9997/metrics")
        worker_metrics = get_metrics_from_url("http://127.0.0.1:9977/metrics")
        all_metrics = {"supervisor_metrics": supervisor_metrics, "worker_metrics": worker_metrics}
        rendered = env.get_template('metrics.jinja').render(all_metrics)
        output_file_path = os.path.join(output_dir, "metrics.rst")
        with open(output_file_path, 'w') as output_file:
            output_file.write(rendered)
    except Exception:
        print("Skip generate metrics doc, please start a local xinference server by: `xinference-local -mp 9977`.")


if __name__ == "__main__":
    main()

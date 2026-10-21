# Copyright (c) 2024 Hongji Wang (jijijiang77@gmail.com)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# fork-patch: every frontend below the fbank one pulls a heavy optional
# dependency stack (s3prl, openai-whisper, transformers+peft). This module is
# imported indirectly by `wespeaker.models.speaker_model` (via
# `redimnet2 -> wespeaker.frontend.tfmel`), i.e. by *every* entry point. Register
# each optional frontend only when its dependency stack is importable, so that
# the plain fbank path (the fork's whole similarity pipeline) keeps working on
# minimal environments. Upstream imports all of them unconditionally.

from .tfmel import TFMelFrontend

frontend_class_dict = {
    'fbank': None,
    'tfmel': TFMelFrontend,
}

try:
    from .s3prl import S3prlFrontend
    frontend_class_dict['s3prl'] = S3prlFrontend
except ImportError:  # pragma: no cover - optional dependency
    pass

try:
    from .whisper_encoder import whisper_encoder
    frontend_class_dict['whisper_encoder'] = whisper_encoder
except ImportError:  # pragma: no cover - optional dependency
    pass

try:
    from .w2vbert import W2VBertFrontend
    frontend_class_dict['w2vbert'] = W2VBertFrontend
except ImportError:  # pragma: no cover - optional dependency
    pass

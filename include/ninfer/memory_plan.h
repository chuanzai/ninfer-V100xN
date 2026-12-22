#pragma once
#include "ninfer/types.h"

namespace ninfer {
// Host-only SM70 plan at the requested capacity. No CUDA context or weight upload.
LoadSummary estimate_qwen4_memory(const EngineOptions& options);
}

#include <gufo/ext/generated/nemochonk_exl3_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "engine.hpp"
#include "probe.hpp"
#include "runner.hpp"
#include "text/tool_dialect.hpp"

void nemochonk_exl3_provider_register(gufo::ext::Registry& registry) {
  namespace nx = gufo::ext::nemochonk_exl3;
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk_exl3::kProvider_nemochonk_exl3);
  gufo::ext::RegisterToolDialect(nx::text::dialect::MakeToolDialect());
#if defined(ENGINE_ENABLE_HIP)
  gufo::ext::TextSpeculativeDefaults spec{};
  spec.backend = "mtp";
  spec.max_draft_tokens = nx::kServeDrafts;
  spec.min_draft_tokens = 1;
  gufo::ext::TextProvider desc{};
  desc.id = "nemochonk-exl3";
  desc.probe = &nx::ProbeNemoChonkExl3;
  desc.create = &nx::CreateNemoChonkExl3Runner;
  desc.speculative_defaults = {spec};
  desc.bench_concurrency = true;
  registry.AddTextProvider(std::move(desc));
#endif
}

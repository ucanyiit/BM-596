export function llmColumnLabel(modelLabel: string): string {
  return modelLabel ? `LLM (${modelLabel})` : "LLM";
}

export function formatScore(score: number): string {
  const rounded = Math.ceil(Number(score) * 100) / 100;
  return rounded.toFixed(2);
}

export function formatProviderLabel(provider?: string): string {
  if (provider === "ollama") {
    return "Ollama";
  }
  if (provider === "deepinfra") {
    return "DeepInfra";
  }
  return provider ?? "LLM";
}

export function formatLlmModelOption(
  model: string,
  providers?: Record<string, string>,
): string {
  const provider = providers?.[model];
  if (!provider) {
    return model;
  }
  return `${model} (${formatProviderLabel(provider)})`;
}

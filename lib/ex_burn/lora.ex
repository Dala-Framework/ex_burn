defmodule ExBurn.Lora do
  @moduledoc """
  Minimal LoRA/QLoRA adapter support (scope B).

  This module provides config validation and adapter-parameter creation for
  supported dense/linear-style parameter keys. QLoRA is capability-gated.
  """

  @enforce_keys [:rank]
  defstruct rank: 1, alpha: 1.0, dropout: 0.0, target_keys: [], qlora: false

  @type t :: %__MODULE__{
          rank: pos_integer(),
          alpha: number(),
          dropout: number(),
          target_keys: [String.t()],
          qlora: boolean()
        }

  @spec new(keyword()) :: {:ok, t()} | {:error, String.t()}
  def new(opts \\ []) do
    cfg = struct(__MODULE__, opts)

    cond do
      not is_integer(cfg.rank) or cfg.rank <= 0 ->
        {:error, "rank must be a positive integer"}

      not is_number(cfg.alpha) ->
        {:error, "alpha must be a number"}

      not is_number(cfg.dropout) or cfg.dropout < 0 or cfg.dropout >= 1 ->
        {:error, "dropout must be in [0, 1)"}

      not is_list(cfg.target_keys) ->
        {:error, "target_keys must be a list"}

      cfg.qlora and not qlora_supported?() ->
        {:error, "QLoRA is not supported on this runtime/backend"}

      true ->
        {:ok, %{cfg | target_keys: Enum.map(cfg.target_keys, &to_string/1)}}
    end
  end

  @spec new!(keyword()) :: t()
  def new!(opts \\ []) do
    case new(opts) do
      {:ok, cfg} -> cfg
      {:error, reason} -> raise ArgumentError, reason
    end
  end

  @spec apply_adapters(map(), t()) :: {:ok, map()} | {:error, String.t()}
  def apply_adapters(params, %__MODULE__{} = cfg) when is_map(params) do
    missing = Enum.reject(cfg.target_keys, &Map.has_key?(params, &1))

    if missing != [] do
      {:error, "unknown LoRA target keys: #{inspect(missing)}"}
    else
      adapters =
        Enum.reduce(cfg.target_keys, %{}, fn key, acc ->
          w = Map.fetch!(params, key)
          shape = Nx.shape(w)

          case shape do
            {out, inp} ->
              a = Nx.broadcast(Nx.tensor(0.0, type: Nx.type(w)), {out, cfg.rank})
              b = Nx.broadcast(Nx.tensor(0.0, type: Nx.type(w)), {cfg.rank, inp})

              acc
              |> Map.put(key <> ".lora_a", a)
              |> Map.put(key <> ".lora_b", b)

            _ ->
              acc
          end
        end)

      {:ok, Map.merge(params, adapters)}
    end
  end

  @spec qlora_supported?() :: boolean()
  def qlora_supported? do
    # Capability-gated: no quantized Burn backend path exposed in this runtime yet.
    false
  end

  @spec apply_to_model(ExBurn.Model.t(), t()) :: {:ok, ExBurn.Model.t()} | {:error, String.t()}
  def apply_to_model(%ExBurn.Model{} = model, %__MODULE__{} = cfg) do
    with {:ok, params} <- apply_adapters(model.params, cfg) do
      model = ExBurn.Model.update_params(model, params)
      model = ExBurn.Model.freeze(model, cfg.target_keys)
      {:ok, model}
    end
  end
end

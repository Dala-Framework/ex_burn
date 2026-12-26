defmodule ExBurn.Runtime do
  @moduledoc """
  Behaviour and resolver for pluggable tensor runtime adapters.

  ExBurn executes tensor operations through a runtime adapter. The default
  runtime is `ExBurn.Runtime.BurnNif`, which delegates to the Burn-backed
  Rustler NIF.

  ## Configuration

      config :ex_burn, :runtime, MyApp.CustomRuntime

  An explicit runtime can also be passed to `resolve/1` as `:runtime`.
  """

  @type op :: atom()
  @type args :: list()
  @type runtime :: module()

  @callback available_ops() :: [op()]
  @callback handle(op(), args()) :: {:ok, term()} | {:error, term()}

  @default_runtime ExBurn.Runtime.BurnNif

  @doc "Returns the default runtime adapter module."
  @spec default() :: runtime()
  def default, do: @default_runtime

  @doc """
  Resolves the runtime adapter.

  Resolution order:
  1. explicit `:runtime` option
  2. application config `:ex_burn, :runtime`
  3. `ExBurn.Runtime.BurnNif`
  """
  @spec resolve(keyword() | map() | nil) :: runtime()
  def resolve(opts \\ [])

  def resolve(opts) when is_list(opts) do
    Keyword.get(opts, :runtime) || Application.get_env(:ex_burn, :runtime, @default_runtime)
  end

  def resolve(%{} = opts) do
    Map.get(opts, :runtime) || Application.get_env(:ex_burn, :runtime, @default_runtime)
  end

  def resolve(_), do: Application.get_env(:ex_burn, :runtime, @default_runtime)

  @doc """
  Executes an operation through the resolved runtime adapter.

  Returns `{:ok, result}` or `{:error, %ExBurn.Error{}}`.
  """
  @spec execute(op(), args(), keyword() | map() | nil) ::
          {:ok, term()} | {:error, ExBurn.Error.t()}
  def execute(op, args \\ [], opts \\ []) when is_atom(op) and is_list(args) do
    runtime = resolve(opts)

    case runtime.handle(op, args) do
      {:ok, result} ->
        {:ok, result}

      {:error, %ExBurn.Error{} = error} ->
        {:error, %{error | op: error.op || op}}

      {:error, reason} ->
        {:error, %ExBurn.Error{op: op, reason: reason}}

      other ->
        {:error, %ExBurn.Error{op: op, reason: {:invalid_runtime_response, runtime, other}}}
    end
  rescue
    e in ExBurn.Error ->
      {:error, %{e | op: e.op || op}}

    e ->
      {:error, %ExBurn.Error{op: op, reason: Exception.message(e)}}
  end

  @doc """
  Executes an operation and raises `ExBurn.Error` on failure.
  """
  @spec execute!(op(), args(), keyword() | map() | nil) :: term()
  def execute!(op, args \\ [], opts \\ []) do
    case execute(op, args, opts) do
      {:ok, result} -> result
      {:error, %ExBurn.Error{} = error} -> raise error
    end
  end

  @doc "Returns true when the resolved runtime reports support for `op`."
  @spec supports?(op(), keyword() | map() | nil) :: boolean()
  def supports?(op, opts \\ []) when is_atom(op) do
    runtime = resolve(opts)

    Code.ensure_loaded?(runtime) and function_exported?(runtime, :available_ops, 0) and
      op in runtime.available_ops()
  end
end

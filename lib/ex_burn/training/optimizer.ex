defmodule ExBurn.Training.Optimizer do
  @moduledoc false

  alias ExBurn.Model

  @spec step(Model.t(), map()) :: Model.t()
  def step(%Model{optimizer_state: %{type: :multi, groups: groups}} = model, grads) do
    validate_group_mapping!(groups, model.params)
    original = model.params

    {new_groups, new_params} =
      Enum.reduce(groups, {%{}, model.params}, fn {name, g}, {gacc, pacc} ->
        group_params = Map.take(pacc, g.keys)

        group_model = %{
          model
          | optimizer: g.optimizer,
            optimizer_state: g.optimizer_state,
            params: group_params
        }

        group_grads = Map.take(grads, g.keys)
        stepped = step(group_model, group_grads)

        new_g = %{
          g
          | optimizer_state: stepped.optimizer_state,
            keys: g.keys,
            optimizer: g.optimizer
        }

        {Map.put(gacc, name, new_g), Map.merge(pacc, stepped.params)}
      end)

    %{
      model
      | params: restore_frozen(new_params, original, model.frozen_layers),
        optimizer_state: %{type: :multi, groups: new_groups}
    }
  end

  def step(%Model{optimizer: :adam, optimizer_state: state, params: params} = model, grads) do
    t = state.t + 1
    lr = state.learning_rate
    beta1 = state.beta1
    beta2 = state.beta2
    epsilon = state.epsilon

    {new_m, new_v, new_params} =
      Enum.reduce(params, {state.m, state.v, %{}}, fn {key, param}, {m_acc, v_acc, p_acc} ->
        grad = Map.get(grads, key, Nx.broadcast(Nx.tensor(0.0), Nx.shape(param)))
        m_t = Nx.add(Nx.multiply(beta1, Map.get(m_acc, key)), Nx.multiply(1.0 - beta1, grad))

        v_t =
          Nx.add(
            Nx.multiply(beta2, Map.get(v_acc, key)),
            Nx.multiply(1.0 - beta2, Nx.multiply(grad, grad))
          )

        m_hat = Nx.divide(m_t, 1.0 - :math.pow(beta1, t))
        v_hat = Nx.divide(v_t, 1.0 - :math.pow(beta2, t))
        update = Nx.divide(m_hat, Nx.add(Nx.sqrt(v_hat), epsilon))
        new_param = Nx.subtract(param, Nx.multiply(lr, update))
        {Map.put(m_acc, key, m_t), Map.put(v_acc, key, v_t), Map.put(p_acc, key, new_param)}
      end)

    %{
      model
      | params: restore_frozen(new_params, params, model.frozen_layers),
        optimizer_state: %{state | m: new_m, v: new_v, t: t}
    }
  end

  def step(%Model{optimizer: :sgd, optimizer_state: state, params: params} = model, grads) do
    lr = state.learning_rate
    momentum = state.momentum
    nesterov = Map.get(state, :nesterov, false)

    {new_velocity, new_params} =
      Enum.reduce(params, {state.velocity, %{}}, fn {key, param}, {vel_acc, p_acc} ->
        grad = Map.get(grads, key, Nx.broadcast(Nx.tensor(0.0), Nx.shape(param)))
        v_t = Nx.add(Nx.multiply(momentum, Map.get(vel_acc, key)), grad)

        {update, stored_v} =
          if nesterov do
            {Nx.add(Nx.multiply(momentum, v_t), grad), v_t}
          else
            {v_t, v_t}
          end

        new_param = Nx.subtract(param, Nx.multiply(lr, update))
        {Map.put(vel_acc, key, stored_v), Map.put(p_acc, key, new_param)}
      end)

    %{
      model
      | params: restore_frozen(new_params, params, model.frozen_layers),
        optimizer_state: %{state | velocity: new_velocity}
    }
  end

  def step(%Model{optimizer: :rmsprop, optimizer_state: state, params: params} = model, grads) do
    lr = state.learning_rate
    decay = state.decay
    epsilon = state.epsilon

    {new_cache, new_params} =
      Enum.reduce(params, {state.cache, %{}}, fn {key, param}, {cache_acc, p_acc} ->
        grad = Map.get(grads, key, Nx.broadcast(Nx.tensor(0.0), Nx.shape(param)))

        cache_t =
          Nx.add(
            Nx.multiply(decay, Map.get(cache_acc, key)),
            Nx.multiply(1.0 - decay, Nx.multiply(grad, grad))
          )

        update = Nx.divide(grad, Nx.add(Nx.sqrt(cache_t), epsilon))
        new_param = Nx.subtract(param, Nx.multiply(lr, update))
        {Map.put(cache_acc, key, cache_t), Map.put(p_acc, key, new_param)}
      end)

    %{
      model
      | params: restore_frozen(new_params, params, model.frozen_layers),
        optimizer_state: %{state | cache: new_cache}
    }
  end

  def step(%Model{} = model, _grads), do: model

  defp restore_frozen(new_params, _original, nil), do: new_params

  defp restore_frozen(new_params, original, frozen_layers) do
    Enum.reduce(new_params, new_params, fn {k, _v}, acc ->
      key = to_string(k)
      layer = key |> String.split(".") |> hd()

      frozen? =
        MapSet.member?(frozen_layers, key) or MapSet.member?(frozen_layers, layer)

      if frozen? and Map.has_key?(original, k) do
        Map.put(acc, k, Map.fetch!(original, k))
      else
        acc
      end
    end)
  end

  @spec init_grouped_state(map(), map(), keyword()) :: map()
  def init_grouped_state(params, optimizers, opts \\ [])
      when is_map(params) and is_map(optimizers) do
    groups =
      Enum.into(optimizers, %{}, fn {name, spec} ->
        keys = Map.get(spec, :keys) || Map.get(spec, "keys") || []
        keys = Enum.map(keys, &to_string/1)
        optimizer = Map.get(spec, :optimizer) || Map.get(spec, "optimizer") || :adam

        lr =
          Map.get(spec, :learning_rate) || Map.get(spec, "learning_rate") ||
            Keyword.get(opts, :learning_rate, 0.001)

        group_params = Map.take(params, keys)

        %{
          keys: keys,
          optimizer: optimizer,
          optimizer_state: init_state(optimizer, lr, group_params)
        }
        |> then(&{name, &1})
      end)

    validate_group_mapping!(groups, params)
    %{type: :multi, groups: groups}
  end

  @spec init_state(atom(), number(), map()) :: map()
  def init_state(:adam, lr, params) do
    %{
      type: :adam,
      learning_rate: lr,
      beta1: 0.9,
      beta2: 0.999,
      epsilon: 1.0e-8,
      m: initialize_zeros_like(params),
      v: initialize_zeros_like(params),
      t: 0
    }
  end

  def init_state(:sgd, lr, params) do
    %{
      type: :sgd,
      learning_rate: lr,
      momentum: 0.9,
      nesterov: false,
      velocity: initialize_zeros_like(params)
    }
  end

  def init_state(:rmsprop, lr, params) do
    %{
      type: :rmsprop,
      learning_rate: lr,
      decay: 0.9,
      epsilon: 1.0e-8,
      cache: initialize_zeros_like(params)
    }
  end

  defp validate_group_mapping!(groups, params) do
    keys = Enum.flat_map(groups, fn {_name, g} -> g.keys end)
    dupes = keys -- Enum.uniq(keys)

    if dupes != [],
      do: raise(ArgumentError, "overlapping parameter group keys: #{inspect(Enum.uniq(dupes))}")

    unknown = keys -- Map.keys(params)

    if unknown != [],
      do: raise(ArgumentError, "unknown parameter group keys: #{inspect(Enum.uniq(unknown))}")

    missing = Map.keys(params) -- keys

    if missing != [] and map_size(groups) > 0 do
      # allow partial? no, spec says incomplete mapping is error
      raise(
        ArgumentError,
        "incomplete parameter group mapping, missing keys: #{inspect(missing)}"
      )
    end

    :ok
  end

  defp initialize_zeros_like(params) when is_map(params) do
    Enum.map(params, fn
      {key, %Nx.Tensor{} = value} ->
        {key, Nx.broadcast(Nx.tensor(0.0, type: Nx.type(value)), Nx.shape(value))}

      {key, _} ->
        {key, Nx.tensor(0.0)}
    end)
    |> Map.new()
  end
end

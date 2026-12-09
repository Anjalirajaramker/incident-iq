# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

defmodule FlagdUiWeb.FeatureController do
  use FlagdUiWeb, :controller

  def read(conn, _params) do
    %{"flags" => flags} = GenServer.call(Storage, :read)

    json(conn, %{"flags" => flags})
  end

  def write(conn, %{"data" => data}) do
    payload = Jason.encode!(data)
    GenServer.cast(Storage, {:replace, payload})

    json(conn, %{})
  end

  def set_fault_flags(conn, params) do
    if not authorized_for_local_faults?(conn) do
      conn
      |> put_status(:not_found)
      |> json(%{"error" => "not found"})
    else
      case params do
        %{"variants" => variants} ->
          run_id = Map.get(params, "run_id")
          clear_run_id = Map.get(params, "clear_run_id", false)

          if (Map.keys(params) -- ["variants", "run_id", "clear_run_id"]) != [] do
            conn
            |> put_status(:bad_request)
            |> json(%{"error" => "unsupported request field"})
          else
            case FlagdUi.Storage.set_fault_flags(variants, run_id, clear_run_id) do
              :ok ->
                json(conn, %{"updated" => true})

              {:error, reason} ->
                conn
                |> put_status(:bad_request)
                |> json(%{"error" => reason})
            end
          end

        _ ->
          conn
          |> put_status(:bad_request)
          |> json(%{"error" => "variants map is required"})
      end
    end
  end

  defp authorized_for_local_faults?(conn) do
    case {
      System.get_env("INCIDENTIQ_FAULT_API_TOKEN"),
      Plug.Conn.get_req_header(conn, "x-incidentiq-fault-token")
    } do
      {expected, [provided]}
      when is_binary(expected) and byte_size(expected) >= 32 and
             byte_size(provided) == byte_size(expected) ->
        Plug.Crypto.secure_compare(expected, provided)

      _ ->
        false
    end
  end
end

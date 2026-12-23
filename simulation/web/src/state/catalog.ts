/** Lists and descriptions that every page needs and that change rarely or never. */

import { api } from "../api/client";
import { fetchQuery, invalidate, useQuery } from "./query";

export const useMeta = () => useQuery("meta", api.meta);
export const useSchemas = () => useQuery("schemas", api.schemas);
export const useChannels = () => useQuery("channels", api.channels);
export const useParameters = () => useQuery("parameters", api.parameters);
export const useMaterials = () => useQuery("materials", api.materials);
export const useVehicles = () => useQuery("vehicles", api.vehicles.list);

export const fetchVehicles = () => fetchQuery("vehicles", api.vehicles.list);
/** After saving, creating or deleting a vehicle. */
export const refreshVehicles = () => invalidate("vehicles");

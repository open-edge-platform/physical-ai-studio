import { SchemaDynamicCameraInput, SchemaSimulationCameraInput } from './openapi-spec';

/** Payloads are supplied by installed camera catalogs rather than a fixed driver union. */
export type SchemaProjectCamera =
    | SchemaSimulationCameraInput
    | (Omit<SchemaDynamicCameraInput, 'payload'> & {
          payload: {
              width?: number | null;
              height?: number | null;
              fps?: number | null;
              [key: string]: unknown;
          };
      });

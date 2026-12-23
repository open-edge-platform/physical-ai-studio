import {
    SchemaBaslerCameraInput,
    SchemaDynamicCameraInput,
    SchemaIpCameraInput,
    SchemaRealsenseCameraInput,
    SchemaSimulationCameraInput,
    SchemaUsbCameraInput,
} from './openapi-spec';

//
export type SchemaProjectCamera =
    | SchemaUsbCameraInput
    | SchemaBaslerCameraInput
    | SchemaIpCameraInput
    | SchemaRealsenseCameraInput
    | SchemaSimulationCameraInput
    | (Omit<SchemaDynamicCameraInput, 'payload'> & {
          payload: {
              width?: number | null;
              height?: number | null;
              fps?: number | null;
              [key: string]: unknown;
          };
      });

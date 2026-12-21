import { $api } from '../../../api/client';
import { SchemaRecordingEnvironment } from '../../../api/openapi-spec';

export const useRecordingEnvironmentsQuery = (datasetId: string | null | undefined) =>
    $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/recording-environments',
        { params: { path: { dataset_id: datasetId ?? '' } } },
        { enabled: datasetId != null }
    );

export const getUniqueRecordingEnvironmentId = (associations: SchemaRecordingEnvironment[] | undefined) =>
    associations?.length === 1 ? associations[0].environment_id : undefined;

export const useDatasetEnvironmentQuery = (projectId: string, datasetId: string | null | undefined) => {
    const associations = useRecordingEnvironmentsQuery(datasetId);
    const environmentId = getUniqueRecordingEnvironmentId(associations.data);

    const environment = $api.useQuery(
        'get',
        '/api/projects/{project_id}/environments/{environment_id}',
        { params: { path: { project_id: projectId, environment_id: environmentId ?? '' } } },
        { enabled: environmentId !== undefined }
    );

    return { data: environment.data, isLoading: associations.isLoading || environment.isLoading };
};

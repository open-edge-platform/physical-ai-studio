import { useEffect } from 'react';

import { Divider, Flex, Loading, Text, View } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { FormHeading } from '../../../components/form-heading/form-heading';
import { RadioDisclosure } from '../../../components/radio-disclosure-group/radio-disclosure-group';
import { featureFlags } from '../../../config/feature-flags';
import { useProjectId } from '../../../features/projects/use-project';
import { paths } from '../../../paths';
import { CameraIcon } from './camera-icon';
import { CatalogCameraFields } from './components/catalog-camera-fields';
import { useAvailableCameras } from './components/use-camera-data';
import { SimulationFormFields } from './drivers/simulation';
import { useCameraForm, useSetCameraForm } from './provider';
import { SubmitNewCameraButton } from './submit-new-camera-button';
import { UpdateCameraButton } from './update-camera-button';

const CameraFormFields = ({ isEdit }: { isEdit: boolean }) => {
    const { state } = useCameraForm();
    const { setActiveDriver } = useSetCameraForm();
    const { data: catalog, isPending: isCatalogPending } = $api.useQuery('get', '/api/cameras/catalog');
    const { data: hardware, isPending: isHardwarePending } = useAvailableCameras(!isEdit);
    const entries = (catalog ?? []).filter(
        (entry) =>
            entry.configurable &&
            (!entry.discoverable || hardware?.some(({ driver }) => driver === entry.type)) &&
            (entry.type !== 'ipcam' || featureFlags.ipCamera)
    );
    useEffect(() => {
        if (!isEdit && catalog && hardware && !entries.some((entry) => entry.type === state.activeDriver)) {
            const nextDriver = entries[0]?.type ?? '';
            if (nextDriver !== state.activeDriver) setActiveDriver(nextDriver);
        }
    }, [catalog, entries, hardware, isEdit, state.activeDriver, setActiveDriver]);
    if (isEdit) {
        const entry = catalog?.find((item) => item.type === state.activeDriver);
        return entry ? <CatalogCameraFields entry={entry} /> : <Text>This camera integration is unavailable.</Text>;
    }
    if (isCatalogPending || isHardwarePending) {
        return (
            <View paddingY='size-200'>
                <Flex alignItems='center' gap='size-150' justifyContent={'center'} direction='column'>
                    <Loading mode='inline' size='S' aria-label='Looking for cameras' />
                    <Text UNSAFE_style={{ color: 'var(--spectrum-global-color-gray-700)' }}>Looking for cameras…</Text>
                </Flex>
            </View>
        );
    }
    const items = entries.map((entry) => ({
        label: entry.display_name,
        value: entry.type,
        icon: <CameraIcon type={entry.type} width='24px' />,
        content: <CatalogCameraFields entry={entry} />,
    }));
    return (
        <RadioDisclosure
            value={state.activeDriver}
            setValue={(value) => setActiveDriver(String(value))}
            items={items}
        />
    );
};

export const CameraForm = ({ isEdit = false }) => {
    const { project_id } = useProjectId();
    const { state } = useCameraForm();
    return (
        <Flex direction='column' gap='size-200'>
            <FormHeading
                heading={isEdit ? 'Update camera' : 'Configure new camera'}
                backTo={paths.project.cameras.index({ project_id })}
                backLabel='Back to cameras'
            />
            <Divider orientation='horizontal' size='S' />
            <Flex direction='column' gap='size-200'>
                {isEdit && state.activeDriver === 'simulation' ? (
                    <SimulationFormFields />
                ) : (
                    <CameraFormFields isEdit={isEdit} />
                )}
                <Divider orientation='horizontal' size='S' />
                <View>{isEdit ? <UpdateCameraButton /> : <SubmitNewCameraButton />}</View>
            </Flex>
        </Flex>
    );
};

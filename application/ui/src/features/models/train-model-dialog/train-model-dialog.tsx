import { useMemo, useState } from 'react';

import {
    ActionButton,
    Button,
    ButtonGroup,
    Content,
    Dialog,
    Divider,
    Flex,
    Footer,
    Heading,
    Icon,
    Key,
    Text,
    View,
} from '@geti-ui/ui';
import { Refresh } from '@geti-ui/ui/icons';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { SchemaTrainJob as SchemaJob } from '../../../api/openapi-spec';
import { isOperationalIssue, issueToasts, showIssueError } from '../../../components/notification/issue-toasts';
import { useProject } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { buildTrainJobPayload } from './build-train-job-payload';
import { ExportStep } from './export-step';
import { FeatureMappingStep } from './feature-mapping-step';
import { SetupStep } from './setup-step';
import { TrainingDeviceInfo } from './training-device-info';
import { TrainingParameters } from './training-parameters';
import { TrainingSummaryNote } from './training-summary-note';
import { useAvailablePolicies } from './use-available-policies';
import { useExportBackends } from './use-export-backends';
import { useFeatureMapping } from './use-feature-mapping';
import { useTrainingConfig } from './use-training-config';
import { targetRawId, useTrainingTarget } from './use-training-target';
import { getWizardSteps, WizardStep } from './wizard-steps';

export type SchemaTrainJob = Omit<SchemaJob, 'payload'> & {
    payload: SchemaJob['payload'];
};

export type { TrainingTargetKind, TrainingTargetOption, TrainingTargetStatusVariant } from './use-training-target';

interface TrainModelDialogProps {
    close: (job: SchemaJob | undefined) => void;
    defaultMaxEpochs?: number;
}

export const TrainModelDialog = ({ close, defaultMaxEpochs }: TrainModelDialogProps) => {
    const target = useTrainingTarget();
    const { datasets, id: projectId } = useProject();

    const [currentStep, setCurrentStep] = useState<WizardStep>('setup');
    const [selectedPolicy, setSelectedPolicy] = useState('act');
    const [customName, setCustomName] = useState<string>();

    const defaultDatasetId = datasets.length === 1 ? (datasets[0].id ?? null) : null;
    const [selectedDataset, setSelectedDataset] = useState<Key | null>(defaultDatasetId);

    const { availablePolicies, isLoadingPolicies, policiesUnavailable } = useAvailablePolicies(target.remoteTrainerId);

    const { data: selectedDatasetEpisodes } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes',
        { params: { path: { dataset_id: selectedDataset?.toString() ?? '' } } },
        { enabled: selectedDataset !== null }
    );

    const episodeLengths = useMemo(
        () => selectedDatasetEpisodes?.map(({ length }) => length),
        [selectedDatasetEpisodes]
    );

    const datasetStats = useMemo(() => {
        if (selectedDatasetEpisodes === undefined) {
            return undefined;
        }

        return {
            episodes: selectedDatasetEpisodes.length,
            frames: selectedDatasetEpisodes.reduce((total, { length }) => total + length, 0),
            tasks: new Set(selectedDatasetEpisodes.flatMap(({ tasks }) => tasks)).size,
        };
    }, [selectedDatasetEpisodes]);

    const {
        data: policyAccess,
        isLoading: isCheckingPolicyAccess,
        isError: policyAccessCheckFailed,
    } = $api.useQuery('get', '/api/policies/{policy}/training-backend/{backend}/huggingface-access', {
        params: { path: { policy: selectedPolicy, backend: target.targetConnectionMode ?? 'local' } },
    });

    // A denied Studio token also blocks Modal: it takes precedence over the deployed secret.
    // Don't require a Studio token for Modal, since the deployed function can supply its own.
    const hasRequiredHuggingFaceDependency =
        policyAccess?.requirements.some((requirement) => requirement.required) ?? true;
    const policyAccessBlocksTraining =
        isCheckingPolicyAccess ||
        (!target.isModalTarget && policyAccessCheckFailed && hasRequiredHuggingFaceDependency) ||
        policyAccess?.requirements.some(
            ({ required, status }) => required && (status === 'denied' || status === 'missing_token')
        ) === true;

    const trainingConfig = useTrainingConfig({
        selectedPolicy,
        deviceType: target.deviceType,
        defaultMaxEpochs,
        episodeLengths,
    });

    // Cameras are mapped onto the policy's fixed camera slots; the mapping lives
    // here so the step can be left and re-entered without losing it.
    const featureMapping = useFeatureMapping(trainingConfig.cameraSlots, selectedDataset?.toString());

    // Which formats the trained model is exported to; the policy decides what is
    // on offer.
    const exportSelection = useExportBackends(selectedPolicy, target.remoteTrainerId);

    const trainMutation = $api.useMutation('post', '/api/jobs:train', {
        meta: {
            invalidates: [['get', '/api/jobs']],
        },
    });
    // `save` awaits health re-checks before it ever calls `mutateAsync`, so
    // `trainMutation.isPending` alone doesn't cover the whole submission window
    // — a double-click (or the dialog's slow close after success) can start a
    // second `save()` call while the first one is still awaiting those checks.
    const [isSubmitting, setIsSubmitting] = useState(false);
    const [submitError, setSubmitError] = useState<string | null>(null);

    const selectedPolicyName = availablePolicies.find((policy) => policy.id === selectedPolicy)?.name ?? selectedPolicy;
    const name = customName ?? selectedPolicyName;

    // Setup selections must remain valid throughout the wizard.
    const isSetupIncomplete =
        !selectedDataset ||
        !trainingConfig.configurationReady ||
        !trainingConfig.isBudgetValid ||
        !selectedPolicy ||
        policiesUnavailable ||
        isLoadingPolicies ||
        !availablePolicies.some((policy) => policy.id === selectedPolicy) ||
        target.targetId === null ||
        target.remoteUnavailable ||
        target.selectedGpuUnavailable ||
        policyAccessBlocksTraining;

    // Policies without a fixed camera order skip the feature-mapping step.
    const hasCameraSlots = trainingConfig.cameraSlots.length > 0;
    const steps = useMemo(() => getWizardSteps(hasCameraSlots), [hasCameraSlots]);
    const hasFeatureMapping = steps.includes('feature-mapping');
    // Switching to a policy that skips a step can leave `currentStep` behind, and
    // the setup step is the only one every policy has.
    const activeStep = steps.includes(currentStep) ? currentStep : 'setup';
    const currentStepIndex = steps.indexOf(activeStep);
    const isLastStep = currentStepIndex === steps.length - 1;

    const isStepBlocked =
        isSetupIncomplete ||
        ((activeStep === 'training-parameters' || activeStep === 'export') &&
            (!name.trim() || !trainingConfig.isBudgetValid)) ||
        // Checked on every step from the mapping on, not just its own: the dataset's
        // cameras can finish loading after Next was pressed and turn the mapping invalid.
        (hasFeatureMapping && activeStep !== 'setup' && featureMapping.error !== null) ||
        (activeStep === 'export' && (exportSelection.isLoading || exportSelection.error !== null));

    const selectedDatasetName =
        datasets.find((dataset) => dataset.id === selectedDataset?.toString())?.name ?? 'No dataset';

    const goToStep = (offset: number) => {
        const nextStep = steps[currentStepIndex + offset];

        if (nextStep !== undefined) {
            setCurrentStep(nextStep);
        }
    };

    const save = async () => {
        if (isSubmitting) {
            return;
        }

        const datasetId = selectedDataset?.toString();

        if (
            !name.trim() ||
            !datasetId ||
            !selectedPolicy ||
            target.selectedTarget === null ||
            !trainingConfig.configurationReady ||
            !trainingConfig.isBudgetValid
        ) {
            return;
        }

        setIsSubmitting(true);
        setSubmitError(null);
        try {
            if (policiesUnavailable || !availablePolicies.some((policy) => policy.id === selectedPolicy)) {
                setSubmitError('This policy is not available on the selected training target.');
                return;
            }
            if (exportSelection.isLoading) {
                setSubmitError('Export formats are still loading. Try again in a moment.');
                return;
            }
            if (target.selectedGpuUnavailable) {
                setSubmitError('The selected GPU is no longer available. Choose another GPU.');
                return;
            }
            let submissionDevice = target.activeDevice;
            if (target.isRemoteTarget) {
                // Final guard: the remote trainer may have gone offline since the last
                // poll, so re-check availability right before submitting the job.
                const latestHealth = await target.checkRemoteTrainerHealth();
                if (latestHealth?.issues?.length) {
                    issueToasts.replaceSource(`trainer:${targetRawId(target.selectedTarget.id)}`, latestHealth.issues);
                    return;
                }
                if (
                    latestHealth === null ||
                    latestHealth.status === 'unreachable' ||
                    (target.isOnDemandTarget && latestHealth.status !== 'healthy')
                ) {
                    setSubmitError("Can't reach the remote trainer right now. Make sure it's running, then try again.");
                    return;
                }
                submissionDevice = target.resolveRemoteSubmissionDevice(latestHealth);
                if (target.selectedGpuKey !== null && submissionDevice === null) {
                    setSubmitError('The selected GPU is no longer available on this trainer. Choose another GPU.');
                    return;
                }
            }

            const payload = buildTrainJobPayload({
                datasetId,
                projectId,
                modelName: name,
                policy: selectedPolicy,
                config: trainingConfig.state,
                activeLimit: trainingConfig.activeLimit,
                distillLimit: trainingConfig.distillLimit,
                isLoraRequested: trainingConfig.isLoraRequested,
                isSnapflowRequested: trainingConfig.isSnapflowRequested,
                hasFeatureMapping,
                imageKeyReorderMap: featureMapping.imageKeyReorderMap,
                // With no formats on offer, there was nothing to choose from,
                // so fall back to exporting every supported format rather than sending [].
                exportBackends: exportSelection.backends.length > 0 ? exportSelection.selectedBackends : null,
                isRemoteTarget: target.isRemoteTarget,
                remoteTrainerId: target.remoteTrainerId,
                isModalTarget: target.isModalTarget,
                modalGpu: target.modalGpu,
                submissionDevice,
            });

            const response = await trainMutation.mutateAsync({ body: payload });
            close(response as SchemaTrainJob | undefined);
        } catch (error) {
            if (isOperationalIssue(error)) {
                showIssueError(error);
                return;
            }
            setSubmitError(getApiErrorMessage(error) ?? 'The job could not be submitted. Try again.');
        } finally {
            setIsSubmitting(false);
        }
    };

    return (
        <Dialog size='L' UNSAFE_style={{ width: 'fit-content' }}>
            <Heading>
                <Flex justifyContent={'space-between'}>
                    <Text> Train model</Text>

                    <TrainingDeviceInfo
                        targetKind={target.selectedTarget?.kind ?? 'local'}
                        remoteHealth={target.remoteTrainerHealth ?? null}
                        device={target.activeDevice}
                        isRemoteDeviceBusy={target.selectedGpuBusy}
                        isCheckingRemote={target.isCheckingRemoteTrainer}
                    />
                </Flex>
            </Heading>
            <Divider />
            <Content width={'700px'}>
                <Flex direction='column' gap='size-200' width='100%'>
                    {activeStep !== 'setup' && (
                        <TrainingSummaryNote
                            name={activeStep === 'export' ? name : undefined}
                            device={target.summaryDevice}
                            dataset={selectedDatasetName}
                            datasetStats={datasetStats}
                            policy={selectedPolicyName}
                        />
                    )}

                    {submitError !== null && <InlineAlert variant='error'>{submitError}</InlineAlert>}
                    <View minHeight='size-3600'>
                        {activeStep === 'setup' &&
                            !trainingConfig.configurationReady &&
                            trainingConfig.configurationFailed && (
                                <InlineAlert variant='error'>
                                    Could not load this policy&apos;s training defaults.{' '}
                                    <Button
                                        variant='secondary'
                                        onPress={() => void trainingConfig.refetchConfiguration()}
                                    >
                                        Retry
                                    </Button>
                                </InlineAlert>
                            )}
                        {activeStep === 'setup' && (
                            <SetupStep
                                target={target}
                                dataset={{ selected: selectedDataset, onChange: setSelectedDataset }}
                                policy={{
                                    selected: selectedPolicy,
                                    onChange: (policy) => {
                                        if (policy !== selectedPolicy) {
                                            trainingConfig.resetPolicyApplication();
                                            setSelectedPolicy(policy);
                                        }
                                    },
                                }}
                            />
                        )}

                        {activeStep === 'feature-mapping' && (
                            <FeatureMappingStep policyName={selectedPolicyName} mapping={featureMapping} />
                        )}

                        {activeStep === 'training-parameters' && (
                            <TrainingParameters name={name} onNameChange={setCustomName} config={trainingConfig} />
                        )}

                        {activeStep === 'export' && (
                            <ExportStep policyName={selectedPolicyName} selection={exportSelection} />
                        )}
                    </View>
                </Flex>
            </Content>
            {activeStep === 'training-parameters' && (
                <Footer>
                    <ActionButton
                        isQuiet
                        isDisabled={!trainingConfig.isDirty || isSubmitting}
                        onPress={trainingConfig.resetToDefaults}
                    >
                        <Flex alignItems={'center'} gap='size-100'>
                            <Refresh />
                            <Text>Reset to defaults</Text>
                        </Flex>
                    </ActionButton>
                </Footer>
            )}
            <ButtonGroup>
                <Button variant='secondary' onPress={() => close(undefined)} isDisabled={isSubmitting}>
                    Cancel
                </Button>
                <Button
                    variant='secondary'
                    onPress={() => goToStep(-1)}
                    isDisabled={currentStepIndex === 0 || isSubmitting}
                >
                    Back
                </Button>
                {isLastStep ? (
                    <Button
                        variant='accent'
                        onPress={save}
                        isPending={isSubmitting}
                        isDisabled={isStepBlocked || isSubmitting}
                    >
                        Train
                    </Button>
                ) : (
                    <Button variant='accent' onPress={() => goToStep(1)} isDisabled={isStepBlocked}>
                        Next
                    </Button>
                )}
            </ButtonGroup>
        </Dialog>
    );
};

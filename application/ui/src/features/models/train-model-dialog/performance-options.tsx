import { Disclosure, DisclosurePanel, DisclosureTitle, Item, Picker } from '@geti-ui/ui';

import { FieldHelp } from './field-help';
import { OptionToggle } from './option-toggle';
import { TrainingConfig } from './use-training-config';

import classes from './train-model-dialog.module.css';

export const RECOMMENDED_PRECISION: Record<string, string> = {
    cuda: 'bf16-mixed',
};

export const PRECISION_LABELS: Record<string, string> = {
    'bf16-mixed': 'BF16 Mixed',
    'bf16-true': 'BF16 True',
    '32-true': '32-bit',
};

interface PerformanceOptionsProps {
    config: TrainingConfig;
}

const formatWorkersSummary = (numWorkers: TrainingConfig['state']['numWorkers']): string => {
    const value = String(numWorkers ?? 'auto');
    if (value === 'auto') {
        return 'Auto workers';
    }
    return value === '1' ? '1 worker' : `${value} workers`;
};

export const PerformanceOptions = ({ config }: PerformanceOptionsProps) => {
    const { state, dispatch, help, deviceType, recommendedPrecision } = config;

    const precisionKey = String(state.precision ?? '32-true');
    const precisionLabel = PRECISION_LABELS[precisionKey] ?? precisionKey;
    const summaryParts = [precisionLabel, formatWorkersSummary(state.numWorkers)];
    if (state.compileModel) {
        summaryParts.push('Compile on');
    }

    const defaultPrecisionForDevice = deviceType ? (RECOMMENDED_PRECISION[deviceType] ?? '32-true') : undefined;
    const precisionDescription = recommendedPrecision
        ? `${PRECISION_LABELS[recommendedPrecision] ?? recommendedPrecision} recommended by this policy's defaults`
        : deviceType && defaultPrecisionForDevice
          ? `${PRECISION_LABELS[defaultPrecisionForDevice]} recommended for ${deviceType.toUpperCase()}`
          : undefined;

    return (
        <div className={classes.advancedSection}>
            <div className={classes.advancedHelp}>
                <FieldHelp title='Advanced performance & hardware' ariaLabel='Advanced performance and hardware help'>
                    Defaults are tuned for your selected policy and device. Expand this section to manually override
                    numerical precision, data-loading workers, or torch.compile.
                </FieldHelp>
            </div>
            <Disclosure isQuiet>
                <DisclosureTitle>
                    <span className={classes.advancedHeader}>
                        <span className={classes.advancedTitle}>Advanced performance &amp; hardware</span>
                        <span className={classes.advancedSummary}>{summaryParts.join(' · ')}</span>
                    </span>
                </DisclosureTitle>
                <DisclosurePanel>
                    <div className={classes.advancedPanelContent}>
                        <div className={classes.advancedGrid}>
                            <Picker
                                width='100%'
                                label='Precision'
                                description={precisionDescription}
                                selectedKey={state.precision}
                                onSelectionChange={(value) => dispatch({ type: 'setPrecision', value })}
                                contextualHelp={
                                    <FieldHelp title='Training precision'>
                                        {help['precision'] ?? (
                                            <>
                                                Controls numerical precision during training. BF16 Mixed uses
                                                half-precision where safe for faster training and lower memory usage.
                                                BF16 True runs entirely in BF16 for maximum speed. 32-bit uses full
                                                precision for maximum numerical stability.
                                            </>
                                        )}
                                    </FieldHelp>
                                }
                            >
                                <Item key='bf16-mixed'>BF16 Mixed</Item>
                                <Item key='bf16-true'>BF16 True</Item>
                                <Item key='32-true'>32-bit</Item>
                            </Picker>
                            <Picker
                                width='100%'
                                label='Data Workers'
                                selectedKey={state.numWorkers}
                                onSelectionChange={(value) => dispatch({ type: 'setNumWorkers', value })}
                                contextualHelp={
                                    <FieldHelp title='Data workers'>
                                        {help['num_workers'] ?? (
                                            <>
                                                Number of parallel processes for loading training data. Auto selects a
                                                value based on available CPU cores. More workers can speed up training
                                                but use more memory.
                                            </>
                                        )}
                                    </FieldHelp>
                                }
                            >
                                <Item key='auto'>Auto</Item>
                                <Item key='0'>0 (main process)</Item>
                                <Item key='1'>1</Item>
                                <Item key='2'>2</Item>
                                <Item key='4'>4</Item>
                                <Item key='8'>8</Item>
                                <Item key='16'>16</Item>
                            </Picker>
                        </div>
                        <OptionToggle
                            label='Compile model'
                            isSelected={state.compileModel}
                            onChange={(value) => dispatch({ type: 'setCompileModel', value })}
                            helpText={
                                help['compile_model'] ?? (
                                    <>
                                        Enables torch.compile for all policies. Can significantly speed up training
                                        after an initial compilation warmup, but increases startup time.
                                    </>
                                )
                            }
                        />
                    </div>
                </DisclosurePanel>
            </Disclosure>
        </div>
    );
};

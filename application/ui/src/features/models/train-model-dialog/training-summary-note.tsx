import { Flex, Text, View } from '@geti-ui/ui';

import classes from './train-model-dialog.module.css';

interface TrainingSummaryNoteProps {
    name?: string;
    device: string;
    dataset: string;
    datasetStats?: { episodes: number; frames: number; tasks: number };
    policy: string;
}

const formatCount = (count: number, unit: string) => `${count.toLocaleString()} ${unit}${count === 1 ? '' : 's'}`;

const SummaryItem = ({ label, value, detail }: { label: string; value: string; detail?: string }) => (
    <Flex direction='column' gap='size-50' minWidth={0}>
        <Text UNSAFE_className={classes.summaryLabel}>{label}</Text>
        <Text UNSAFE_className={classes.summaryValue}>{value}</Text>
        {detail !== undefined && <Text UNSAFE_className={classes.summaryDetail}>{detail}</Text>}
    </Flex>
);

/**
 * Recap of earlier selections, including the name after training parameters.
 *
 * The later steps configure a run whose device, dataset and policy are already
 * settled, and those three decide what the rest of the wizard even means — an
 * empty camera slot is fine for one policy and wrong for another — so they stay
 * in view instead of being a step away.
 */
export const TrainingSummaryNote = ({ name, device, dataset, datasetStats, policy }: TrainingSummaryNoteProps) => (
    <View backgroundColor='gray-75' borderRadius='regular' paddingX='size-150' paddingY='size-100'>
        <div className={classes.summaryGrid}>
            {name !== undefined && <SummaryItem label='Name' value={name} />}
            <SummaryItem label='Device' value={device} />
            <SummaryItem
                label='Dataset'
                value={dataset}
                detail={
                    datasetStats &&
                    [
                        formatCount(datasetStats.episodes, 'episode'),
                        formatCount(datasetStats.frames, 'frame'),
                        formatCount(datasetStats.tasks, 'task'),
                    ].join(' · ')
                }
            />
            <SummaryItem label='Policy' value={policy} />
        </div>
    </View>
);

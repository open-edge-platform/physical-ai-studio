import { Item, TabList, TabPanels, Tabs, View } from '@geti-ui/ui';

import { SchemaModel } from '../../../api/openapi-spec';
import { MetricsContent } from '../metrics/metrics';
import { WandbRunLink } from '../metrics/wandb-run-link';
import { ModelDetails } from '../model-details/model-details';
import { ModelFormats } from '../model-formats/model-formats';

import classes from './model-row-content.module.css';

interface ModelRowContentProps {
    model: SchemaModel;
    wandbRunUrl?: unknown;
}

export const ModelRowContent = ({ model, wandbRunUrl }: ModelRowContentProps) => {
    return (
        <View UNSAFE_className={classes.modelRowContent}>
            <Tabs>
                <TabList marginBottom={'size-200'}>
                    <Item key='model_formats'>Model formats</Item>
                    <Item key='metrics'>Model Metrics</Item>
                    {/*<Item key='datasets'>Training Datasets</Item>*/}
                    <Item key='training_details'>Training Details</Item>
                </TabList>
                <TabPanels>
                    <Item key='model_formats'>
                        <ModelFormats model={model} />
                    </Item>
                    <Item key='metrics'>
                        <WandbRunLink url={wandbRunUrl} />
                        <MetricsContent modelId={model.id!} />
                    </Item>
                    {/*<Item key='datasets'>
                        <ComingSoon />
                    </Item>*/}
                    <Item key='training_details'>
                        <ModelDetails model={model} />
                    </Item>
                </TabPanels>
            </Tabs>
        </View>
    );
};

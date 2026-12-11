import { Heading, Text, View } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { AboutSettings } from './about-settings';
import { HuggingFaceSettingsForm } from './huggingface-settings-form';
import { RerunSettingsForm } from './rerun-settings-form';
import { SshSettingsForm } from './ssh-settings-form';
import { TrainerSettingsForm } from './trainer-settings-form';
import { VideoRecordingSettingsForm } from './video-recording-settings-form';
import { WandbSettingsForm } from './wandb-settings-form';

export const GeneralSettings = () => {
    const { data: settings } = $api.useSuspenseQuery('get', '/api/settings');

    return (
        <View padding='size-400' height='100%' maxWidth='240ch' marginX='auto'>
            <Heading level={1}>General</Heading>
            <Text>
                Configure video recording, Rerun visualization, trainer, Hugging Face, and Weights &amp; Biases
                defaults.
            </Text>
            <AboutSettings />
            <HuggingFaceSettingsForm huggingface={settings.huggingface} />
            <WandbSettingsForm wandb={settings.wandb} />
            <VideoRecordingSettingsForm videoRecording={settings.video_recording} />
            <RerunSettingsForm rerun={settings.rerun} />
            <TrainerSettingsForm trainer={settings.trainer} />
            <SshSettingsForm ssh={settings.ssh} />
        </View>
    );
};

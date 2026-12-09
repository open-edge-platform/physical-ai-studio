import { View } from '@geti-ui/ui';

import { CameraFeed } from '../../features/cameras/camera-feed';
import { useProjectId } from '../../features/projects/use-project';
import { useCamera } from '../../features/robots/use-camera';

export const Camera = () => {
    const projectCamera = useCamera();
    const { project_id } = useProjectId();

    return (
        <View height='100%' minHeight={0} padding='size-400'>
            <CameraFeed camera={projectCamera} alignProjectId={project_id} />
        </View>
    );
};

import { ReactComponent as WebcamIcon } from '../../../assets/icons/webcam.svg';

interface SourceIconProps {
    width?: string;
}

export const CameraIcon = ({ width }: SourceIconProps) => <WebcamIcon width={width} />;

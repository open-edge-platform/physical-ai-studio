import { useEffect, useRef } from 'react';

import { fetchClient } from '../../../api/client';
import { SchemaEpisodeVideo } from '../../../api/openapi-spec';
import { useFittedMediaSize } from '../../cameras/use-fitted-media-size';
import { useEpisodeViewer } from './episode-viewer-provider.component';
import { Player } from './use-player';

type EpisodeVideoProps = {
    url: string | undefined;
    player: Player;
    episodeVideo: SchemaEpisodeVideo | undefined;
};

const EpisodeVideo = ({ url, player, episodeVideo }: EpisodeVideoProps) => {
    const videoRef = useRef<HTMLVideoElement>(null);

    useEffect(() => {
        const video = videoRef.current;
        const start = episodeVideo?.start;
        if (!video || start === undefined || !Number.isFinite(start)) return;

        video.currentTime = player.timeRef.current + start;
        if (player.isPlaying) {
            video.play();
        } else {
            video.pause();
        }
    }, [player, episodeVideo?.start, videoRef]);

    useEffect(() => {
        const video = videoRef.current;
        const start = episodeVideo?.start;

        if (video && player.isSeeking && start !== undefined && Number.isFinite(start)) {
            const interval = setInterval(() => {
                video.currentTime = player.timeRef.current + start;
            }, 1000 / 60);
            return () => clearInterval(interval);
        }
    }, [player, episodeVideo?.start]);

    const { containerRef, width, height } = useFittedMediaSize(
        videoRef.current?.videoWidth,
        videoRef.current?.videoHeight
    );

    /* eslint-disable jsx-a11y/media-has-caption */
    return (
        <div ref={containerRef} style={{ height: '100%', width: '100%' }}>
            {url !== undefined && <video ref={videoRef} src={url} preload='metadata' width={width} height={height} />}
        </div>
    );
};

export const EpisodeVideoCell = ({ videoId, datasetId }: { videoId: string; datasetId: string | undefined }) => {
    const { player, episode } = useEpisodeViewer();

    const recorded: SchemaEpisodeVideo | undefined = episode.videos[videoId];

    // Browsers cannot play 12-bit depth video: play its colorized preview, which holds just this
    // episode, so it starts at 0 instead of at the episode's offset in the recorded file.
    const isDepth = recorded?.is_depth ?? false;
    const episodeVideo =
        recorded !== undefined && isDepth ? { ...recorded, start: 0, end: recorded.end - recorded.start } : recorded;

    let url: string | undefined;
    if (recorded !== undefined && datasetId !== undefined) {
        url = isDepth
            ? fetchClient.PATH('/api/dataset/{dataset_id}/episodes/{episode_index}/depth-preview', {
                  params: {
                      path: { dataset_id: datasetId, episode_index: episode.episode_index },
                      query: { video_key: videoId },
                  },
              })
            : fetchClient.PATH('/api/dataset/{dataset_id}/video/{video_path}', {
                  params: {
                      path: {
                          dataset_id: datasetId,
                          video_path: recorded.path,
                      },
                  },
              });
    }

    return <EpisodeVideo key={episode.episode_index} url={url} player={player} episodeVideo={episodeVideo} />;
};

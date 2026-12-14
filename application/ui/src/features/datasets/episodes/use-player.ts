import { RefObject, useEffect, useRef, useState } from 'react';

import { SchemaEpisode } from '../../../api/openapi-spec';

export enum PlayState {
    Paused,
    Playing,
}

export interface Player {
    timeRef: RefObject<number>;
    duration: number;
    state: PlayState;
    seekTick: number;
    isPlaying: boolean;
    isPaused: boolean;
    play: () => void;
    preview: (start: number, end: number) => void;
    pause: () => void;
    rewind: () => void;
    seek: (time: number) => void;
}

export interface FrameSeek {
    frame: number;
}

export const usePlayer = (episode: SchemaEpisode, frameSeek?: FrameSeek): Player => {
    const [state, setState] = useState<PlayState>(PlayState.Paused);
    const [seekTick, setSeekTick] = useState(0);
    const [previewRange, setPreviewRange] = useState<{ start: number; end: number } | null>(null);
    const timeRef = useRef(0);
    const duration = episode.length / episode.fps;
    const frameTime = 1 / episode.fps;

    const setTimeSynced = (newTime: number) => {
        timeRef.current = newTime;
    };

    const play = () => {
        setPreviewRange(null);
        if (timeRef.current + frameTime > duration) {
            setTimeSynced(0);
        }
        setState(PlayState.Playing);
    };

    const preview = (start: number, end: number) => {
        setTimeSynced(start);
        setPreviewRange({ start, end });
        setState(PlayState.Playing);
    };

    const pause = () => {
        setState(PlayState.Paused);
    };

    const rewind = () => {
        setTimeSynced(0);
    };

    const seek = (newTime: number) => {
        setTimeSynced(newTime);
        setState(PlayState.Paused);
        setSeekTick((tick) => tick + 1);
    };

    useEffect(() => {
        setTimeSynced(frameSeek ? Math.max(0, Math.min(episode.length - 1, frameSeek.frame)) / episode.fps : 0);
        setState(PlayState.Paused);
        setSeekTick((tick) => tick + 1);
    }, [episode.episode_index, episode.fps, episode.length, frameSeek]);

    useEffect(() => {
        if (state === PlayState.Playing) {
            const timeAtStart = timeRef.current;
            const worldTimeAtStart = new Date().getTime() / 1000;
            const lastTime = previewRange ? Math.max(previewRange.start, previewRange.end - frameTime) : duration;
            const interval = setInterval(() => {
                const now = new Date().getTime() / 1000;
                const nextTime = timeAtStart + now - worldTimeAtStart;
                if (nextTime >= lastTime) {
                    pause();
                }

                timeRef.current = Math.min(nextTime, lastTime);
            }, frameTime * 1000);
            return () => clearInterval(interval);
        }
    }, [state, duration, frameTime, previewRange]);

    return {
        isPlaying: state === PlayState.Playing,
        isPaused: state === PlayState.Paused,
        timeRef,
        duration,
        state,
        seekTick,
        play,
        preview,
        pause,
        rewind,
        seek,
    };
};

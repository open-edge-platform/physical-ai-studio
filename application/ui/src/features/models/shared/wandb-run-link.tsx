import { Link } from '@geti-ui/ui';
import { LinkOut } from '@geti-ui/ui/icons';

import classes from './wandb-run-link.module.css';

const ALLOWED_WANDB_HOSTS = new Set(['wandb.ai', 'forge.coreweave.com']);

const isAllowedWandbHost = (hostname: string): boolean => {
    const normalized = hostname.toLowerCase().replace(/\.$/, '');
    return ALLOWED_WANDB_HOSTS.has(normalized) || normalized.endsWith('.wandb.ai');
};

export const WandbRunLink = ({ url }: { url: unknown }) => {
    if (typeof url !== 'string' || !URL.canParse(url)) return null;

    const parsed = new URL(url);
    if (parsed.protocol !== 'https:' || parsed.username || parsed.password || !isAllowedWandbHost(parsed.hostname)) {
        return null;
    }

    return (
        // Keep clicks from toggling the expandable row.
        <span className={classes.wandbRunLink} onClick={(event) => event.stopPropagation()}>
            <Link href={parsed.href} target='_blank' rel='noopener noreferrer' isQuiet>
                <span className={classes.content}>
                    W&amp;B run
                    <LinkOut aria-hidden='true' size='XS' />
                </span>
            </Link>
        </span>
    );
};

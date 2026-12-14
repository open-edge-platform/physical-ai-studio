import { Link } from '@geti-ui/ui';
import { LinkOut } from '@geti-ui/ui/icons';

import classes from './wandb-run-link.module.css';

export const WandbRunLink = ({ url }: { url: unknown }) => {
    if (typeof url !== 'string' || !URL.canParse(url)) return null;

    const parsed = new URL(url);
    if (!['https:', 'http:'].includes(parsed.protocol) || parsed.username || parsed.password) return null;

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

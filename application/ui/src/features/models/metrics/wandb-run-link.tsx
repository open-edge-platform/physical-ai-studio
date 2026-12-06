import { Link, View } from '@geti-ui/ui';

export const WandbRunLink = ({ url }: { url: unknown }) => {
    if (typeof url !== 'string' || !URL.canParse(url)) return null;

    const parsed = new URL(url);
    if (!['https:', 'http:'].includes(parsed.protocol) || parsed.username || parsed.password) return null;

    return (
        <View marginBottom='size-200'>
            <Link href={parsed.href} target='_blank' rel='noopener noreferrer'>
                View run in Weights &amp; Biases
            </Link>
        </View>
    );
};

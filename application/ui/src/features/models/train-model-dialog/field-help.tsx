import { ReactNode } from 'react';

import { Content, ContextualHelp, Heading, Text } from '@geti-ui/ui';

interface FieldHelpProps {
    title: string;
    ariaLabel?: string;
    children: ReactNode;
}

export const FieldHelp = ({ title, ariaLabel, children }: FieldHelpProps) => (
    <ContextualHelp variant='info' aria-label={ariaLabel}>
        <Heading>{title}</Heading>
        <Content>
            <Text>{children}</Text>
        </Content>
    </ContextualHelp>
);

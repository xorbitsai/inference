interface ContentItemInfoProps {
  title: React.ReactNode;
  value: React.ReactNode;
}

export const ContentItemInfo = ({ title, value }: ContentItemInfoProps) => {
  return (
    <div className="p-3 rounded-lg bg-muted/50">
      <div className="text-xs text-muted-foreground">{title}</div>
      <div className="font-medium mt-1.5 [overflow-wrap:anywhere]">{value}</div>
    </div>
  );
};

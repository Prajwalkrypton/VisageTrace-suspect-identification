import { useState } from "react";
import { toast } from "sonner";
import { Plus, Trash2, UserPlus, Loader2 } from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Dropzone } from "@/features/investigate/Dropzone";
import { useEnrol } from "@/api/hooks";

interface EnrolDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

interface AttributeRow {
  key: string;
  value: string;
}

export function EnrolDialog({ open, onOpenChange }: EnrolDialogProps) {
  const [photoFile, setPhotoFile] = useState<File | null>(null);
  const [displayName, setDisplayName] = useState("");
  const [attributes, setAttributes] = useState<AttributeRow[]>([]);
  const [validationError, setValidationError] = useState<string | null>(null);

  const enrolMutation = useEnrol();

  const handleAddAttribute = () => {
    setAttributes((prev) => [...prev, { key: "", value: "" }]);
  };

  const handleRemoveAttribute = (index: number) => {
    setAttributes((prev) => prev.filter((_, i) => i !== index));
  };

  const handleAttributeChange = (
    index: number,
    field: "key" | "value",
    val: string
  ) => {
    setAttributes((prev) =>
      prev.map((attr, i) => (i === index ? { ...attr, [field]: val } : attr))
    );
  };

  const resetForm = () => {
    setPhotoFile(null);
    setDisplayName("");
    setAttributes([]);
    setValidationError(null);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!photoFile) {
      setValidationError("Please upload a portrait photo for enrolment.");
      return;
    }
    if (!displayName.trim()) {
      setValidationError("Subject display name is required.");
      return;
    }

    setValidationError(null);
    const fd = new FormData();
    fd.append("photo", photoFile);
    fd.append("display_name", displayName.trim());

    // Pack valid key-value attribute rows into a JSON dictionary
    const attrRecord: Record<string, string> = {};
    attributes.forEach((row) => {
      const k = row.key.trim();
      const v = row.value.trim();
      if (k && v) {
        attrRecord[k] = v;
      }
    });
    fd.append("attributes", JSON.stringify(attrRecord));

    enrolMutation.mutate(fd, {
      onSuccess: (data) => {
        toast.success(`Subject enrolled: ${data.display_name} (${data.subject_code})`);
        resetForm();
        onOpenChange(false);
      },
      onError: (err) => {
        setValidationError((err as Error).message || "Failed to enrol subject.");
      },
    });
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(v) => {
        if (!v) resetForm();
        onOpenChange(v);
      }}
    >
      <DialogContent className="max-w-md bg-card border-border text-foreground">
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <DialogHeader>
            <DialogTitle className="text-base font-semibold flex items-center gap-2">
              <UserPlus className="h-4 w-4 text-primary" />
              Enrol New Subject
            </DialogTitle>
            <DialogDescription className="text-xs text-muted-foreground">
              Add a new known identity to the gallery index with a photo and attributes.
            </DialogDescription>
          </DialogHeader>

          {/* Photo Dropzone */}
          <div className="flex flex-col gap-1.5">
            <Label className="text-xs text-muted-foreground">Portrait Photo *</Label>
            <Dropzone
              label="Portrait"
              file={photoFile}
              onFile={setPhotoFile}
              disabled={enrolMutation.isPending}
            />
          </div>

          {/* Display Name */}
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="display-name" className="text-xs text-muted-foreground">
              Display Name *
            </Label>
            <Input
              id="display-name"
              placeholder="e.g. John Doe"
              value={displayName}
              onChange={(e) => {
                setDisplayName(e.target.value);
                if (validationError) setValidationError(null);
              }}
              disabled={enrolMutation.isPending}
              className="h-8 text-xs bg-muted/30"
            />
          </div>

          {/* Attributes dynamic rows */}
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <Label className="text-xs text-muted-foreground">
                Custom Attributes (Optional)
              </Label>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={handleAddAttribute}
                disabled={enrolMutation.isPending}
                className="h-6 px-2 text-[11px] gap-1 text-primary hover:text-primary"
              >
                <Plus className="h-3 w-3" />
                Add field
              </Button>
            </div>

            {attributes.length > 0 && (
              <div className="flex flex-col gap-1.5 max-h-36 overflow-y-auto pr-1">
                {attributes.map((attr, idx) => (
                  <div key={idx} className="flex items-center gap-2">
                    <Input
                      placeholder="key (e.g. sex, age)"
                      value={attr.key}
                      onChange={(e) =>
                        handleAttributeChange(idx, "key", e.target.value)
                      }
                      disabled={enrolMutation.isPending}
                      className="h-7 text-xs flex-1 bg-muted/30"
                    />
                    <Input
                      placeholder="value"
                      value={attr.value}
                      onChange={(e) =>
                        handleAttributeChange(idx, "value", e.target.value)
                      }
                      disabled={enrolMutation.isPending}
                      className="h-7 text-xs flex-1 bg-muted/30"
                    />
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      onClick={() => handleRemoveAttribute(idx)}
                      disabled={enrolMutation.isPending}
                      className="h-7 w-7 p-0 text-muted-foreground hover:text-destructive"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Validation error message */}
          {validationError && (
            <p className="text-xs text-destructive font-medium" role="alert">
              {validationError}
            </p>
          )}

          <DialogFooter className="pt-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => onOpenChange(false)}
              disabled={enrolMutation.isPending}
              className="text-xs"
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              disabled={enrolMutation.isPending}
              className="text-xs gap-1.5"
            >
              {enrolMutation.isPending ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Enrolling…
                </>
              ) : (
                <>
                  <UserPlus className="h-3.5 w-3.5" />
                  Enrol Subject
                </>
              )}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

